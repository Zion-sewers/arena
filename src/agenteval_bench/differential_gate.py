"""Differential new-failure gating (arena#102).

Gate on failures new versus a live-equivalent baseline, never on
absolute failure counts. The identical suite runs (or replays)
against the baseline and against the candidate. A failure present
in both is pre-existing; a failure only in the candidate is new
and blocks, however small the absolute candidate count. A
candidate whose failures are all pre-existing passes, however
large that count, and the report shows the baseline overlap the
pass relied on, plus the named culprit set when it blocks.

The delta is only meaningful when both runs really are the same
suite: same suite id, same suite digest, and outcomes covering
exactly the declared case set in both runs. Any mismatch is
UNKNOWN, which blocks exactly like BLOCK; it is never silently
treated as an empty delta. The baseline must declare itself
live or a replay of live; the candidate run must be a distinct
run from the baseline run.

Honesty boundary: outcomes are recorded judgments supplied by the
caller. This module computes and seals the differential decision;
it does not execute the suite and does not certify that the
recorded outcomes were honestly produced, and baseline kind and suite digest are equally
caller-asserted. A report is sealed in the minting process: its
content hash is an HMAC under a module-private per-process key
and its mint token is not an init field, so mutation (including
dataclasses.replace and in-place writes), subclassing, or direct
construction does not verify, and the hash cannot be recomputed
by a caller. The seal does not travel across processes; the
recorded hash identifies the report content, it is not a
portable proof.

Evidence: established (Software Engineering at Google, ch. 23,
differential / culprit-finding practice; the decision rule and
sealing here are this module's own and are pinned by its tests).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Final

SCHEMA_VERSION: Final = "1.0"
MAX_CASES: Final = 10_000
MAX_ID_LEN: Final = 128
MAX_JSON_BYTES: Final = 4_000_000
_DIGEST_RE: Final = re.compile(r"[0-9a-f]{64}\Z")


class DifferentialGateError(ValueError):
    """Raised when differential-gate inputs are malformed."""


class Outcome(Enum):
    PASS = "pass"
    FAIL = "fail"


class BaselineKind(Enum):
    LIVE = "live"
    REPLAY_OF_LIVE = "replay_of_live"


class DifferentialVerdict(Enum):
    PASS = "PASS"
    BLOCK = "BLOCK"
    UNKNOWN = "UNKNOWN"


def _check_id(name: str, value: object) -> str:
    if type(value) is not str:
        raise DifferentialGateError(f"{name} must be a string")
    if (
        not value
        or len(value) > MAX_ID_LEN
        or value != value.strip()
        or any(c.isspace() for c in value)
    ):
        raise DifferentialGateError(
            f"{name} must be a whitespace-free token of at most "
            f"{MAX_ID_LEN} characters"
        )
    return value


def _check_digest(name: str, value: object) -> str:
    if type(value) is not str or not _DIGEST_RE.match(value):
        raise DifferentialGateError(
            f"{name} must be a lowercase sha256 hex digest"
        )
    return value


@dataclass(frozen=True)
class CaseOutcome:
    case_id: str
    outcome: Outcome

    def __post_init__(self) -> None:
        _check_id("case_id", self.case_id)
        if type(self.outcome) is not Outcome:
            raise DifferentialGateError("outcome must be an Outcome")


@dataclass(frozen=True)
class SuiteRun:
    """One recorded run of a declared suite."""

    run_id: str
    suite_id: str
    suite_digest: str
    outcomes: tuple[CaseOutcome, ...]

    def __post_init__(self) -> None:
        _check_id("run_id", self.run_id)
        _check_id("suite_id", self.suite_id)
        _check_digest("suite_digest", self.suite_digest)
        if type(self.outcomes) is not tuple:
            raise DifferentialGateError("outcomes must be a tuple")
        if len(self.outcomes) > MAX_CASES:
            raise DifferentialGateError(
                f"outcomes exceed the {MAX_CASES} case cap"
            )
        seen: set[str] = set()
        for entry in self.outcomes:
            if type(entry) is not CaseOutcome:
                raise DifferentialGateError(
                    "outcomes must contain exact CaseOutcome values"
                )
            if entry.case_id in seen:
                raise DifferentialGateError(
                    f"duplicate case_id in run {self.run_id!r}"
                )
            seen.add(entry.case_id)

    @property
    def failures(self) -> frozenset[str]:
        return frozenset(
            e.case_id for e in self.outcomes if e.outcome is Outcome.FAIL
        )

    @property
    def case_ids(self) -> frozenset[str]:
        return frozenset(e.case_id for e in self.outcomes)


@dataclass(frozen=True)
class DifferentialCase:
    """A baseline run, a candidate run, and the declared case set."""

    case_ids: tuple[str, ...]
    baseline_kind: BaselineKind
    baseline: SuiteRun
    candidate: SuiteRun

    def __post_init__(self) -> None:
        if type(self.case_ids) is not tuple:
            raise DifferentialGateError("case_ids must be a tuple")
        if not self.case_ids:
            raise DifferentialGateError("case_ids must not be empty")
        if len(self.case_ids) > MAX_CASES:
            raise DifferentialGateError(
                f"case_ids exceed the {MAX_CASES} case cap"
            )
        for case_id in self.case_ids:
            _check_id("case_id", case_id)
        if len(set(self.case_ids)) != len(self.case_ids):
            raise DifferentialGateError("duplicate case_id in case_ids")
        if type(self.baseline_kind) is not BaselineKind:
            raise DifferentialGateError(
                "baseline_kind must be a BaselineKind"
            )
        for name, run in (
            ("baseline", self.baseline),
            ("candidate", self.candidate),
        ):
            if type(run) is not SuiteRun:
                raise DifferentialGateError(f"{name} must be a SuiteRun")

    def run(self) -> DifferentialReport:
        return evaluate_differential(self)


_MINT: Final = object()
_SEAL_KEY: Final = os.urandom(32)


@dataclass(frozen=True)
class DifferentialReport:
    """Sealed differential decision. Minted only by evaluation."""

    verdict: DifferentialVerdict
    suite_id: str
    suite_digest: str
    baseline_run_id: str
    candidate_run_id: str
    baseline_kind: BaselineKind
    new_failures: tuple[str, ...]
    baseline_overlap: tuple[str, ...]
    fixed_failures: tuple[str, ...]
    baseline_failures: tuple[str, ...]
    candidate_failures: tuple[str, ...]
    culprit_set_size: int
    reasons: tuple[str, ...]
    content_hash: str = ""
    _seal: object = field(
        default=None, init=False, repr=False, compare=False
    )

    def to_dict(self) -> dict[str, object]:
        verify_differential_report(self)
        return {
            "schema_version": SCHEMA_VERSION,
            "verdict": self.verdict.value,
            "suite_id": self.suite_id,
            "suite_digest": self.suite_digest,
            "baseline_run_id": self.baseline_run_id,
            "candidate_run_id": self.candidate_run_id,
            "baseline_kind": self.baseline_kind.value,
            "new_failures": list(self.new_failures),
            "baseline_overlap": list(self.baseline_overlap),
            "fixed_failures": list(self.fixed_failures),
            "baseline_failures": list(self.baseline_failures),
            "candidate_failures": list(self.candidate_failures),
            "culprit_set_size": self.culprit_set_size,
            "baseline_failure_count": len(self.baseline_failures),
            "candidate_failure_count": len(self.candidate_failures),
            "reasons": list(self.reasons),
            "content_hash": self.content_hash,
        }


def _content_hash(report: DifferentialReport) -> str:
    payload = {
        "verdict": report.verdict.value,
        "suite_id": report.suite_id,
        "suite_digest": report.suite_digest,
        "baseline_run_id": report.baseline_run_id,
        "candidate_run_id": report.candidate_run_id,
        "baseline_kind": report.baseline_kind.value,
        "new_failures": list(report.new_failures),
        "baseline_overlap": list(report.baseline_overlap),
        "fixed_failures": list(report.fixed_failures),
        "baseline_failures": list(report.baseline_failures),
        "candidate_failures": list(report.candidate_failures),
        "culprit_set_size": report.culprit_set_size,
        "reasons": list(report.reasons),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hmac.new(
        _SEAL_KEY, blob.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def verify_differential_report(report: object) -> DifferentialReport:
    """Refuse forged, mutated, or subclassed reports."""
    if type(report) is not DifferentialReport:
        raise DifferentialGateError(
            "report must be an exact DifferentialReport"
        )
    if report._seal is not _MINT:
        raise DifferentialGateError("report was not minted by evaluation")
    if type(report.verdict) is not DifferentialVerdict:
        raise DifferentialGateError("verdict must be a DifferentialVerdict")
    if type(report.baseline_kind) is not BaselineKind:
        raise DifferentialGateError("baseline_kind must be a BaselineKind")
    for name in (
        "new_failures",
        "baseline_overlap",
        "fixed_failures",
        "baseline_failures",
        "candidate_failures",
        "reasons",
    ):
        value = getattr(report, name)
        if type(value) is not tuple or any(
            type(v) is not str for v in value
        ):
            raise DifferentialGateError(f"{name} must be a tuple of strings")
    if type(report.culprit_set_size) is not int:
        raise DifferentialGateError("culprit_set_size must be an int")
    # Internal consistency: the named sets must satisfy the delta
    # algebra, so even a hash-consistent forgery cannot claim PASS
    # while carrying new failures.
    new = set(report.new_failures)
    overlap = set(report.baseline_overlap)
    fixed = set(report.fixed_failures)
    base = set(report.baseline_failures)
    cand = set(report.candidate_failures)
    if report.verdict is DifferentialVerdict.UNKNOWN:
        # The delta is not meaningful; no culprit set may be named.
        if new or overlap or fixed or report.culprit_set_size != 0:
            raise DifferentialGateError(
                "UNKNOWN report must not name a culprit set"
            )
        if type(report.content_hash) is not str or not hmac.compare_digest(
            report.content_hash, _content_hash(report)
        ):
            raise DifferentialGateError("report content hash mismatch")
        return report
    if (
        len(new) != len(report.new_failures)
        or len(overlap) != len(report.baseline_overlap)
        or len(fixed) != len(report.fixed_failures)
        or len(base) != len(report.baseline_failures)
        or len(cand) != len(report.candidate_failures)
        or report.culprit_set_size != len(new)
        or new != cand - base
        or overlap != cand & base
        or fixed != base - cand
    ):
        raise DifferentialGateError("report failure sets are inconsistent")
    if report.verdict is DifferentialVerdict.PASS and new:
        raise DifferentialGateError("PASS report carries new failures")
    if report.verdict is DifferentialVerdict.BLOCK and not new:
        raise DifferentialGateError("BLOCK report carries no new failures")
    if type(report.content_hash) is not str or not hmac.compare_digest(
            report.content_hash, _content_hash(report)
        ):
        raise DifferentialGateError("report content hash mismatch")
    return report


def require_pass(report: object) -> DifferentialReport:
    """Return the report only if it is a sealed PASS."""
    verified = verify_differential_report(report)
    if verified.verdict is not DifferentialVerdict.PASS:
        raise DifferentialGateError(
            f"differential gate did not pass: {verified.verdict.value}"
        )
    return verified


def evaluate_differential(case: DifferentialCase) -> DifferentialReport:
    """Compute the sealed differential decision for one case.

    Validation order is explicit: exact types first (in the case
    constructor), then suite identity, run distinctness, and case
    coverage. Identity or coverage failure is UNKNOWN, never an
    empty delta. Only then is the delta computed, and the verdict
    reads the delta alone; absolute counts are context.
    """
    if type(case) is not DifferentialCase:
        raise DifferentialGateError("case must be an exact DifferentialCase")
    baseline, candidate = case.baseline, case.candidate
    reasons: list[str] = []
    if baseline.suite_id != candidate.suite_id:
        reasons.append("suite_id mismatch between baseline and candidate")
    if baseline.suite_digest != candidate.suite_digest:
        reasons.append(
            "suite_digest mismatch: runs are not the identical suite"
        )
    if baseline.run_id == candidate.run_id:
        reasons.append("baseline and candidate are the same run")
    declared = frozenset(case.case_ids)
    if baseline.case_ids != declared:
        reasons.append(
            "baseline outcomes do not cover exactly the declared cases"
        )
    if candidate.case_ids != declared:
        reasons.append(
            "candidate outcomes do not cover exactly the declared cases"
        )

    base_fail = baseline.failures
    cand_fail = candidate.failures
    new = tuple(sorted(cand_fail - base_fail))
    overlap = tuple(sorted(cand_fail & base_fail))
    fixed = tuple(sorted(base_fail - cand_fail))

    if reasons:
        verdict = DifferentialVerdict.UNKNOWN
        reasons.append(
            "delta not meaningful under UNKNOWN; no culprit set named"
        )
        new = overlap = fixed = ()
    elif new:
        verdict = DifferentialVerdict.BLOCK
        reasons.append(
            f"{len(new)} new failure(s) versus the live-equivalent "
            "baseline; absolute counts do not gate"
        )
    else:
        verdict = DifferentialVerdict.PASS
        reasons.append(
            "no new failures versus the live-equivalent baseline; "
            f"pass relies on {len(overlap)} pre-existing failure(s) "
            "in the baseline overlap"
        )

    report = DifferentialReport(
        verdict=verdict,
        suite_id=candidate.suite_id,
        suite_digest=candidate.suite_digest,
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_kind=case.baseline_kind,
        new_failures=new,
        baseline_overlap=overlap,
        fixed_failures=fixed,
        baseline_failures=tuple(sorted(base_fail)),
        candidate_failures=tuple(sorted(cand_fail)),
        culprit_set_size=len(new),
        reasons=tuple(reasons),
    )
    object.__setattr__(report, "_seal", _MINT)
    object.__setattr__(report, "content_hash", _content_hash(report))
    return verify_differential_report(report)


def _names(values: tuple[str, ...]) -> str:
    if not values:
        return "none"
    shown = ", ".join(values[:20])
    if len(values) > 20:
        shown += f", +{len(values) - 20} more"
    return shown


def render_gate_summary(report: DifferentialReport) -> str:
    verified = verify_differential_report(report)
    unknown = verified.verdict is DifferentialVerdict.UNKNOWN
    lines = [
        f"differential gate: {verified.verdict.value}",
        f"suite: {verified.suite_id} ({verified.suite_digest[:12]})",
        (
            f"baseline: {verified.baseline_run_id} "
            f"({verified.baseline_kind.value}, caller-asserted, "
            f"{len(verified.baseline_failures)} failures, context only)"
        ),
        (
            f"candidate: {verified.candidate_run_id} "
            f"({len(verified.candidate_failures)} failures, context only)"
        ),
        f"culprit_set_size: {verified.culprit_set_size}",
        "new_failures: "
        + ("n/a (UNKNOWN)" if unknown else _names(verified.new_failures)),
        "baseline_overlap: "
        + (
            "n/a (UNKNOWN)"
            if unknown
            else _names(verified.baseline_overlap)
        ),
        "fixed_failures: "
        + (
            "n/a (UNKNOWN)"
            if unknown
            else _names(verified.fixed_failures)
        ),
    ]
    lines.extend(f"reason: {r}" for r in verified.reasons)
    return "\n".join(lines)


# ------------------------------------------------------------------ JSON

_CASE_KEYS: Final = frozenset(
    {"case_ids", "baseline_kind", "baseline", "candidate"}
)
_RUN_KEYS: Final = frozenset(
    {"run_id", "suite_id", "suite_digest", "outcomes"}
)


def _reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise DifferentialGateError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _exact_keys(
    name: str, value: object, keys: frozenset[str]
) -> dict[str, object]:
    if type(value) is not dict:
        raise DifferentialGateError(f"{name} must be a JSON object")
    if set(value) != set(keys):
        raise DifferentialGateError(
            f"{name} must carry exactly the keys {sorted(keys)}"
        )
    return value


def _run_from_json(name: str, value: object) -> SuiteRun:
    data = _exact_keys(name, value, _RUN_KEYS)
    raw_outcomes = data["outcomes"]
    if type(raw_outcomes) is not dict:
        raise DifferentialGateError(f"{name}.outcomes must be an object")
    if len(raw_outcomes) > MAX_CASES:
        raise DifferentialGateError(
            f"{name}.outcomes exceed the {MAX_CASES} case cap"
        )
    outcomes: list[CaseOutcome] = []
    for case_id, raw in raw_outcomes.items():
        if type(raw) is not str:
            raise DifferentialGateError(
                f"{name}.outcomes values must be strings"
            )
        try:
            outcome = Outcome(raw)
        except ValueError:
            raise DifferentialGateError(
                f"{name}.outcomes[{case_id!r}] must be 'pass' or 'fail'"
            ) from None
        outcomes.append(CaseOutcome(case_id=case_id, outcome=outcome))
    return SuiteRun(
        run_id=_check_id(f"{name}.run_id", data["run_id"]),
        suite_id=_check_id(f"{name}.suite_id", data["suite_id"]),
        suite_digest=_check_digest(
            f"{name}.suite_digest", data["suite_digest"]
        ),
        outcomes=tuple(outcomes),
    )


def case_from_json(text: str) -> DifferentialCase:
    """Parse a recorded differential case. Strict at the boundary:
    exact keys, no duplicate JSON keys, no caller-supplied verdict
    or counts; the decision is computed, never read."""
    if type(text) is not str:
        raise DifferentialGateError("case JSON must be a string")
    if len(text.encode("utf-8")) > MAX_JSON_BYTES:
        raise DifferentialGateError("case JSON exceeds the size cap")
    try:
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_constant,
        )
    except DifferentialGateError:
        raise
    except (ValueError, RecursionError) as e:
        raise DifferentialGateError(f"invalid case JSON: {e}") from None
    root = _exact_keys("case", data, _CASE_KEYS)
    raw_ids = root["case_ids"]
    if type(raw_ids) is not list:
        raise DifferentialGateError("case_ids must be an array")
    raw_kind = root["baseline_kind"]
    if type(raw_kind) is not str:
        raise DifferentialGateError("baseline_kind must be a string")
    try:
        kind = BaselineKind(raw_kind)
    except ValueError:
        raise DifferentialGateError(
            "baseline_kind must be 'live' or 'replay_of_live'"
        ) from None
    return DifferentialCase(
        case_ids=tuple(raw_ids),
        baseline_kind=kind,
        baseline=_run_from_json("baseline", root["baseline"]),
        candidate=_run_from_json("candidate", root["candidate"]),
    )


def _reject_constant(value: str) -> object:
    raise DifferentialGateError(f"non-JSON constant not allowed: {value}")


__all__ = [
    "BaselineKind",
    "CaseOutcome",
    "DifferentialCase",
    "DifferentialGateError",
    "DifferentialReport",
    "DifferentialVerdict",
    "Outcome",
    "SuiteRun",
    "case_from_json",
    "evaluate_differential",
    "render_gate_summary",
    "require_pass",
    "verify_differential_report",
]

# Read-only view for callers that want the outcome vocabulary.
OUTCOME_VALUES: Final = MappingProxyType(
    {o.value: o for o in Outcome}
)
