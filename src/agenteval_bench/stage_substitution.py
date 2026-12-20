"""Stage-substitution honesty for pipeline benchmark runs (arena#83).

A pipeline score is only an end-to-end measurement when every stage
actually ran. When a stage is substituted with ground truth, an
oracle, or a stub (simulated OCR fed dataset-provided text, say),
every score at or downstream of that stage measures the remaining
stages in isolation. Reporting such a score as an end-to-end result
is a validity violation, not a measurement: the substituted stage
contributed perfect input it never earned.

Rules enforced here:

1. Declaration is mandatory. The run manifest lists every pipeline
   stage, in order, as executed or substituted. A stage with no
   declaration, a substituted stage with no precise substitution
   description, or an executed stage carrying a substitution
   description fails at authoring time, before any report exists.
2. No end-to-end claims from isolated runs. A run with any
   substituted stage is stage-isolated; the report generator
   rejects end-to-end claims from it. Scores at or downstream of a
   substituted stage carry a ``stage_isolated`` flag naming the
   substituted stages that isolate them.
3. No silent re-promotion. Release-gate evidence validation
   rejects stage-isolated scores whose stage is on the critical
   path, so an isolated score cannot be copied into a release
   packet as if it were end-to-end evidence.

Honesty limits: this module validates declarations, not reality. It
cannot detect a stage that was substituted but declared executed;
that requires instrumentation of the run itself. What it removes is
the honest-but-sloppy path where a declared substitution still
produces an end-to-end headline or release evidence.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "ClaimKind",
    "ClaimRejection",
    "ReleaseGateDecision",
    "ReleaseGateEvidence",
    "ReportClaim",
    "RunCase",
    "RunReport",
    "ScoreFinding",
    "ScoreRecord",
    "StageDeclaration",
    "StageMode",
    "StageSubstitutionError",
    "SubstitutionKind",
    "Verdict",
    "audit_run",
    "case_from_json",
    "check_release_gate",
    "generate_report",
    "render_summary",
]


class StageSubstitutionError(ValueError):
    """Raised when a run manifest is malformed or a claim is rejected."""


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class StageMode(Enum):
    EXECUTED = "executed"
    SUBSTITUTED = "substituted"


class SubstitutionKind(Enum):
    GROUND_TRUTH = "ground_truth"
    ORACLE = "oracle"
    STUB = "stub"


class ClaimKind(Enum):
    END_TO_END = "end_to_end"
    STAGE_ISOLATED = "stage_isolated"


# Descriptions that name no substitution source. A precise
# declaration says what replaced the stage ("OCR substituted with
# dataset-provided text"), not that the run was somehow clean.
_VAGUE_SUBSTITUTIONS = frozenset(
    {
        "clean",
        "clean run",
        "ground truth",
        "oracle",
        "perfect",
        "perfect input",
        "simulated",
        "stub",
        "substituted",
    }
)


def _is_precise_substitution(description: str) -> bool:
    normalized = " ".join(description.lower().split()).strip(" .")
    if normalized in _VAGUE_SUBSTITUTIONS:
        return False
    return len(normalized.split()) >= 3


@dataclass(frozen=True)
class StageDeclaration:
    """One pipeline stage and whether it ran or was substituted.

    ``critical_path`` defaults to True: a stage is assumed to be on
    the critical path unless the manifest explicitly says otherwise,
    so release-gate validation fails closed.
    """

    name: str
    mode: StageMode
    substitution: str = ""
    substitution_kind: SubstitutionKind | None = None
    critical_path: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise StageSubstitutionError("stage name must be non-empty")
        if not isinstance(self.critical_path, bool):
            raise StageSubstitutionError(
                f"stage {self.name}: critical_path must be a boolean"
            )
        if self.mode is StageMode.SUBSTITUTED:
            if self.substitution_kind is None:
                raise StageSubstitutionError(
                    f"stage {self.name}: substituted stage must declare "
                    "substitution_kind (ground_truth, oracle, or stub)"
                )
            if not _is_precise_substitution(self.substitution):
                raise StageSubstitutionError(
                    f"stage {self.name}: substitution must be named "
                    "precisely (what replaced the stage, e.g. 'OCR "
                    "substituted with dataset-provided text'), got "
                    f"{self.substitution!r}"
                )
        else:
            if self.substitution.strip() or self.substitution_kind is not None:
                raise StageSubstitutionError(
                    f"stage {self.name}: executed stage must not carry "
                    "a substitution description or kind; declare it "
                    "substituted if it did not run"
                )

    @property
    def is_substituted(self) -> bool:
        return self.mode is StageMode.SUBSTITUTED

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "mode": self.mode.value,
            "substitution": self.substitution,
            "substitution_kind": (
                self.substitution_kind.value
                if self.substitution_kind is not None
                else None
            ),
            "critical_path": self.critical_path,
        }


@dataclass(frozen=True)
class ScoreRecord:
    """One recorded score, attributed to the stage that produced it."""

    name: str
    stage: str
    value: float

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise StageSubstitutionError("score name must be non-empty")
        if not self.stage.strip():
            raise StageSubstitutionError(
                f"score {self.name}: stage must be non-empty"
            )
        if (
            isinstance(self.value, bool)
            or not isinstance(self.value, (int, float))
            or not math.isfinite(self.value)
        ):
            raise StageSubstitutionError(
                f"score {self.name}: value must be a finite number"
            )


@dataclass(frozen=True)
class ReportClaim:
    """One claim a report wants to make, tied to a recorded score."""

    name: str
    kind: ClaimKind
    score: str
    text: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise StageSubstitutionError("claim name must be non-empty")
        if not self.score.strip():
            raise StageSubstitutionError(
                f"claim {self.name}: score must be non-empty"
            )


@dataclass(frozen=True)
class RunCase:
    """A benchmark run manifest: ordered stages, scores, claims."""

    stages: tuple[StageDeclaration, ...]
    scores: tuple[ScoreRecord, ...] = ()
    claims: tuple[ReportClaim, ...] = ()
    run_id: str = ""

    def __post_init__(self) -> None:
        if not self.stages:
            raise StageSubstitutionError(
                "run manifest must declare at least one pipeline stage; "
                "an undeclared pipeline cannot support any claim"
            )
        stage_names = [stage.name for stage in self.stages]
        if len(set(stage_names)) != len(stage_names):
            raise StageSubstitutionError("duplicate stage names in manifest")
        score_names = [score.name for score in self.scores]
        if len(set(score_names)) != len(score_names):
            raise StageSubstitutionError("duplicate score names in manifest")
        claim_names = [claim.name for claim in self.claims]
        if len(set(claim_names)) != len(claim_names):
            raise StageSubstitutionError("duplicate claim names in manifest")
        declared = set(stage_names)
        for score in self.scores:
            if score.stage not in declared:
                raise StageSubstitutionError(
                    f"score {score.name} references undeclared stage "
                    f"{score.stage!r}; every score stage must be "
                    "declared executed or substituted"
                )
        recorded = set(score_names)
        for claim in self.claims:
            if claim.score not in recorded:
                raise StageSubstitutionError(
                    f"claim {claim.name} references unrecorded score "
                    f"{claim.score!r}"
                )

    @property
    def substituted_stages(self) -> tuple[StageDeclaration, ...]:
        return tuple(stage for stage in self.stages if stage.is_substituted)

    @property
    def is_stage_isolated(self) -> bool:
        return bool(self.substituted_stages)

    @property
    def executed_stage_rate(self) -> float:
        executed = sum(1 for stage in self.stages if not stage.is_substituted)
        return executed / len(self.stages)


@dataclass(frozen=True)
class ScoreFinding:
    """A score with its isolation flag and the stages causing it."""

    name: str
    stage: str
    value: float
    stage_isolated: bool
    isolated_by: tuple[str, ...]
    critical_path: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "stage": self.stage,
            "value": self.value,
            "stage_isolated": self.stage_isolated,
            "isolated_by": list(self.isolated_by),
            "critical_path": self.critical_path,
        }


@dataclass(frozen=True)
class ClaimRejection:
    claim: str
    kind: ClaimKind
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "claim": self.claim,
            "kind": self.kind.value,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RunReport:
    verdict: Verdict
    run_id: str
    stages: tuple[StageDeclaration, ...]
    scores: tuple[ScoreFinding, ...]
    rejections: tuple[ClaimRejection, ...]
    accepted_claims: tuple[str, ...]

    @property
    def is_stage_isolated(self) -> bool:
        return any(stage.is_substituted for stage in self.stages)

    @property
    def executed_stage_rate(self) -> float:
        if not self.stages:
            return 0.0
        executed = sum(1 for stage in self.stages if not stage.is_substituted)
        return executed / len(self.stages)

    def score(self, name: str) -> ScoreFinding | None:
        return next((s for s in self.scores if s.name == name), None)

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "run_id": self.run_id,
            "stage_isolated_run": self.is_stage_isolated,
            "executed_stage_rate": self.executed_stage_rate,
            "stages": [stage.to_dict() for stage in self.stages],
            "scores": [score.to_dict() for score in self.scores],
            "rejections": [r.to_dict() for r in self.rejections],
            "accepted_claims": list(self.accepted_claims),
        }


@dataclass(frozen=True)
class ReleaseGateEvidence:
    """Score names copied into a release-gate packet as evidence."""

    score_names: tuple[str, ...]


@dataclass(frozen=True)
class ReleaseGateDecision:
    allowed: bool
    verdict: Verdict
    reason: str
    rejected_scores: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "allowed": self.allowed,
            "verdict": self.verdict.value,
            "reason": self.reason,
            "rejected_scores": list(self.rejected_scores),
        }


def audit_run(case: RunCase) -> RunReport:
    """Flag isolated scores and reject dishonest claims.

    A score is stage-isolated when its own stage was substituted or
    any upstream stage was: downstream stages consumed substituted
    input, so their scores cannot speak for the full pipeline.
    Scores strictly upstream of every substitution keep their flag
    clear. End-to-end claims are rejected whenever the run contains
    any substituted stage, even one downstream of the claimed score,
    because the claim is about the whole pipeline. With no scores
    or no claims there is nothing to certify: UNKNOWN, never a
    vacuous pass.
    """
    position = {stage.name: index for index, stage in enumerate(case.stages)}
    substituted = case.substituted_stages
    findings: list[ScoreFinding] = []
    for score in case.scores:
        isolated_by = tuple(
            stage.name
            for stage in substituted
            if position[stage.name] <= position[score.stage]
        )
        stage = case.stages[position[score.stage]]
        findings.append(
            ScoreFinding(
                name=score.name,
                stage=score.stage,
                value=float(score.value),
                stage_isolated=bool(isolated_by),
                isolated_by=isolated_by,
                critical_path=stage.critical_path,
            )
        )
    rejections: list[ClaimRejection] = []
    accepted: list[str] = []
    for claim in case.claims:
        if claim.kind is ClaimKind.END_TO_END and substituted:
            names = ", ".join(
                f"{stage.name} ({stage.substitution})" for stage in substituted
            )
            rejections.append(
                ClaimRejection(
                    claim=claim.name,
                    kind=claim.kind,
                    reason=(
                        "end-to-end claim rejected: run is stage-isolated, "
                        f"substituted stages: {names}; only stage-isolated "
                        "claims are valid from this run"
                    ),
                )
            )
        else:
            accepted.append(claim.name)
    if rejections:
        verdict = Verdict.FAIL
    elif not case.scores or not case.claims:
        verdict = Verdict.UNKNOWN
    else:
        verdict = Verdict.PASS
    return RunReport(
        verdict=verdict,
        run_id=case.run_id,
        stages=case.stages,
        scores=tuple(findings),
        rejections=tuple(rejections),
        accepted_claims=tuple(accepted),
    )


def generate_report(case: RunCase) -> RunReport:
    """Generate a report, refusing dishonest end-to-end claims.

    This is the report-generator surface: unlike :func:`audit_run`,
    which records rejections for inspection, generation raises so a
    rejected claim cannot slip into a published report by ignoring
    the verdict field.
    """
    report = audit_run(case)
    if report.rejections:
        details = "; ".join(
            f"{r.claim}: {r.reason}" for r in report.rejections
        )
        raise StageSubstitutionError(f"report generation rejected: {details}")
    return report


def check_release_gate(
    report: RunReport,
    evidence: ReleaseGateEvidence,
    critical_stages: tuple[str, ...] | None = None,
) -> ReleaseGateDecision:
    """Validate release-gate evidence against substitution flags.

    Stage-isolated scores on critical-path stages are rejected: an
    isolated score may inform development, but it is not release
    evidence for the pipeline. ``critical_stages`` overrides the
    manifest critical-path flags when the gate declares its own
    critical path; unknown stage names in it fail closed. Unknown
    or empty evidence is never allowed.
    """
    if not evidence.score_names:
        return ReleaseGateDecision(
            allowed=False,
            verdict=Verdict.UNKNOWN,
            reason="release-gate packet carries no evidence scores",
        )
    if len(set(evidence.score_names)) != len(evidence.score_names):
        return ReleaseGateDecision(
            allowed=False,
            verdict=Verdict.FAIL,
            reason="release-gate packet lists duplicate evidence scores",
        )
    if critical_stages is not None:
        declared = {stage.name for stage in report.stages}
        unknown = sorted(set(critical_stages) - declared)
        if unknown:
            return ReleaseGateDecision(
                allowed=False,
                verdict=Verdict.FAIL,
                reason=(
                    "critical path names undeclared stages: "
                    + ", ".join(unknown)
                ),
            )
        critical = set(critical_stages)
    else:
        critical = None
    rejected: list[str] = []
    reasons: list[str] = []
    for name in evidence.score_names:
        finding = report.score(name)
        if finding is None:
            rejected.append(name)
            reasons.append(f"{name}: not a recorded score in this run")
            continue
        on_critical = (
            finding.stage in critical
            if critical is not None
            else finding.critical_path
        )
        if finding.stage_isolated and on_critical:
            rejected.append(name)
            reasons.append(
                f"{name}: stage_isolated score on critical-path stage "
                f"{finding.stage} (isolated by "
                f"{', '.join(finding.isolated_by)}); isolated scores "
                "are not release evidence"
            )
    if rejected:
        return ReleaseGateDecision(
            allowed=False,
            verdict=Verdict.FAIL,
            reason="; ".join(reasons),
            rejected_scores=tuple(rejected),
        )
    return ReleaseGateDecision(
        allowed=True,
        verdict=Verdict.PASS,
        reason="no stage-isolated score on a critical-path stage in evidence",
    )


def render_summary(report: RunReport) -> str:
    lines = [f"stage-substitution verdict: {report.verdict.value}"]
    for stage in report.stages:
        if stage.is_substituted:
            kind = (
                stage.substitution_kind.value
                if stage.substitution_kind is not None
                else "unknown"
            )
            lines.append(
                f"  STAGE {stage.name}: substituted kind={kind} "
                f"critical={str(stage.critical_path).lower()} "
                f"substitution={stage.substitution}"
            )
        else:
            lines.append(
                f"  STAGE {stage.name}: executed "
                f"critical={str(stage.critical_path).lower()}"
            )
    for score in report.scores:
        flag = "stage_isolated" if score.stage_isolated else "end_to_end"
        lines.append(
            f"  SCORE {score.name} stage={score.stage} "
            f"value={score.value:.4f} {flag}"
        )
    for rejection in report.rejections:
        lines.append(
            f"  REJECTED {rejection.claim} kind={rejection.kind.value}: "
            f"{rejection.reason}"
        )
    for name in report.accepted_claims:
        lines.append(f"  CLAIM {name}: accepted")
    return "\n".join(lines)


_CASE_KEYS = {"stages", "scores", "claims", "run_id"}
_STAGE_KEYS = {
    "name", "mode", "substitution", "substitution_kind", "critical_path",
}
_SCORE_KEYS = {"name", "stage", "value"}
_CLAIM_KEYS = {"name", "kind", "score", "text"}


def _require_object(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise StageSubstitutionError(f"{what} must be a JSON object")
    return value


def _require_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise StageSubstitutionError(f"{what} must be a string")
    return value


def _reject_unknown_keys(
    obj: dict[str, object], allowed: set[str], what: str
) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise StageSubstitutionError(
            f"{what} has unknown keys: {', '.join(unknown)}"
        )


def _enum_value(
    enum_type: type[Enum], value: object, what: str
) -> Enum:
    text = _require_str(value, what)
    for member in enum_type:
        if member.value == text:
            return member
    allowed = ", ".join(str(member.value) for member in enum_type)
    raise StageSubstitutionError(f"{what} must be one of: {allowed}")


def case_from_json(text: str) -> RunCase:
    """Parse a run manifest from strict JSON.

    Every stage must carry an explicit mode: a missing declaration
    fails at authoring time instead of defaulting to executed,
    because a defaulted declaration is exactly how substituted
    stages disappear from reports.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise StageSubstitutionError(f"invalid JSON: {error}") from error
    root = _require_object(payload, "case")
    _reject_unknown_keys(root, _CASE_KEYS, "case")
    raw_stages = root.get("stages")
    if not isinstance(raw_stages, list):
        raise StageSubstitutionError("stages must be a list")
    stages: list[StageDeclaration] = []
    for index, raw in enumerate(raw_stages):
        obj = _require_object(raw, f"stages[{index}]")
        _reject_unknown_keys(obj, _STAGE_KEYS, f"stages[{index}]")
        if "name" not in obj:
            raise StageSubstitutionError(f"stages[{index}] is missing name")
        if "mode" not in obj:
            raise StageSubstitutionError(
                f"stages[{index}] is missing mode; every stage must "
                "declare executed or substituted"
            )
        kind: SubstitutionKind | None = None
        if obj.get("substitution_kind") is not None:
            kind = _enum_value(  # type: ignore[assignment]
                SubstitutionKind,
                obj["substitution_kind"],
                f"stages[{index}].substitution_kind",
            )
        critical = obj.get("critical_path", True)
        if not isinstance(critical, bool):
            raise StageSubstitutionError(
                f"stages[{index}].critical_path must be a boolean"
            )
        stages.append(
            StageDeclaration(
                name=_require_str(obj["name"], f"stages[{index}].name"),
                mode=_enum_value(  # type: ignore[arg-type]
                    StageMode, obj["mode"], f"stages[{index}].mode"
                ),
                substitution=_require_str(
                    obj.get("substitution", ""),
                    f"stages[{index}].substitution",
                ),
                substitution_kind=kind,
                critical_path=critical,
            )
        )
    raw_scores = root.get("scores", [])
    if not isinstance(raw_scores, list):
        raise StageSubstitutionError("scores must be a list")
    scores: list[ScoreRecord] = []
    for index, raw in enumerate(raw_scores):
        obj = _require_object(raw, f"scores[{index}]")
        _reject_unknown_keys(obj, _SCORE_KEYS, f"scores[{index}]")
        value = obj.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise StageSubstitutionError(
                f"scores[{index}].value must be a number"
            )
        scores.append(
            ScoreRecord(
                name=_require_str(obj.get("name"), f"scores[{index}].name"),
                stage=_require_str(obj.get("stage"), f"scores[{index}].stage"),
                value=float(value),
            )
        )
    raw_claims = root.get("claims", [])
    if not isinstance(raw_claims, list):
        raise StageSubstitutionError("claims must be a list")
    claims: list[ReportClaim] = []
    for index, raw in enumerate(raw_claims):
        obj = _require_object(raw, f"claims[{index}]")
        _reject_unknown_keys(obj, _CLAIM_KEYS, f"claims[{index}]")
        if "kind" not in obj:
            raise StageSubstitutionError(
                f"claims[{index}] is missing kind; every claim must "
                "declare end_to_end or stage_isolated"
            )
        claims.append(
            ReportClaim(
                name=_require_str(obj.get("name"), f"claims[{index}].name"),
                kind=_enum_value(  # type: ignore[arg-type]
                    ClaimKind, obj["kind"], f"claims[{index}].kind"
                ),
                score=_require_str(obj.get("score"), f"claims[{index}].score"),
                text=_require_str(
                    obj.get("text", ""), f"claims[{index}].text"
                ),
            )
        )
    return RunCase(
        stages=tuple(stages),
        scores=tuple(scores),
        claims=tuple(claims),
        run_id=_require_str(root.get("run_id", ""), "run_id"),
    )
