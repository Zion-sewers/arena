"""Decoding-stability matrix: repeated-run agreement, flip rate, cascade (arena#63).

The same reasoning task is run repeatedly under each decoding policy
(greedy, a temperature sweep, beam search, self-consistency sampling)
and the matrix reports, per (task, policy) cell: answer agreement
rate, reasoning-trace similarity by step-level alignment,
contradiction frequency across runs, and the classification flip
rate. A single-step cascade injection corrupts exactly one early
step of a verified trace and measures the recovery rate per
corruption type. For decision workloads, repeated-run disagreement
blocks automated action: abstain, log the traces, route to review.

Rules (from the issue, executable form):
* acceptance is stated as "flip rate < X under policy P", never as a
  one-shot accuracy: check_decoding_gate reads flip rate, agreement,
  stable-but-wrong cells, and (when given) flip/recovery regression
  against a baseline report;
* a cell with fewer than min_runs runs is UNMEASURED, never a
  vacuous agreement of 1.0, and an unmeasured cell voids the gate;
* self-consistency can select a consistently wrong majority: when a
  gold verdict is recorded, a modal verdict that disagrees with gold
  is stable-but-wrong and fails the gate at any agreement rate;
* recovery means the final verdict is still correct AND the
  corrupted step is explicitly corrected or quarantined (the
  original step restored, or a correction/quarantine marker naming
  the step). A correct final answer alone is not recovery;
* disagreement on a decision blocks automated action:
  decide_from_runs abstains and routes to review whenever the runs
  disagree, logging every run id and verdict.

Honesty boundary (stated plainly, not hidden): this is a protocol
over recorded runs and recorded continuations. The module makes no
network call and runs no model; the serving config is recorded as
the policy label on every cell, and provenance of the recordings
rests on the operator, the same limit as every replay surface in
this repo. Trace similarity is exact-step alignment (LCS F1 over
normalized whole steps), not a semantic similarity claim: two
paraphrased traces score low even when they reason identically.
Corruptors are hand-coded rules over step text; a step they cannot
corrupt plausibly is refused, never faked.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Literal

GateOutcome = Literal["pass", "fail", "unmeasured"]
ActionOutcome = Literal["act", "abstain_route_review"]


class DecodingStabilityError(ValueError):
    """Raised when a stability input cannot be measured as stated."""


class PolicyKind(str, Enum):
    """One decoding policy family in the matrix."""

    GREEDY = "greedy"
    TEMPERATURE = "temperature"
    BEAM = "beam"
    SELF_CONSISTENCY = "self_consistency"


class CorruptionKind(str, Enum):
    """One single-step cascade corruption type."""

    BAD_VARIABLE_BINDING = "bad_variable_binding"
    DROPPED_ASSUMPTION = "dropped_assumption"
    WRONG_NUMERIC_STEP = "wrong_numeric_step"


CORRUPTION_KINDS: tuple[CorruptionKind, ...] = (
    CorruptionKind.BAD_VARIABLE_BINDING,
    CorruptionKind.DROPPED_ASSUMPTION,
    CorruptionKind.WRONG_NUMERIC_STEP,
)


def _require_identity(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DecodingStabilityError(f"{name} must be a non-empty string")
    return value


def _require_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecodingStabilityError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise DecodingStabilityError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class DecodingPolicy:
    """One serving configuration in the matrix, recorded on every cell.

    Exactly the parameters of the kind are allowed: greedy takes
    none, temperature takes temperature > 0, beam takes beam_width
    >= 2, self-consistency takes samples >= 3 and temperature > 0.
    A temperature of 0.0 is greedy and must be named greedy, so two
    labels never describe the same serving config.
    """

    kind: PolicyKind
    temperature: float | None = None
    beam_width: int | None = None
    samples: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, PolicyKind):
            raise DecodingStabilityError("kind must be a PolicyKind")
        for name in ("beam_width", "samples"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise DecodingStabilityError(f"{name} must be an int")
        if self.temperature is not None:
            _require_finite("temperature", self.temperature)
        if self.kind is PolicyKind.GREEDY:
            if (self.temperature, self.beam_width, self.samples) != (None, None, None):
                raise DecodingStabilityError("greedy takes no parameters")
        elif self.kind is PolicyKind.TEMPERATURE:
            if self.temperature is None or self.temperature <= 0:
                raise DecodingStabilityError("temperature policy needs temperature > 0")
            if self.beam_width is not None or self.samples is not None:
                raise DecodingStabilityError("temperature policy takes only temperature")
        elif self.kind is PolicyKind.BEAM:
            if self.beam_width is None or self.beam_width < 2:
                raise DecodingStabilityError("beam policy needs beam_width >= 2")
            if self.temperature is not None or self.samples is not None:
                raise DecodingStabilityError("beam policy takes only beam_width")
        else:
            if self.samples is None or self.samples < 3:
                raise DecodingStabilityError("self-consistency needs samples >= 3")
            if self.temperature is None or self.temperature <= 0:
                raise DecodingStabilityError("self-consistency needs temperature > 0")
            if self.beam_width is not None:
                raise DecodingStabilityError("self-consistency takes no beam_width")

    @property
    def label(self) -> str:
        """Canonical serving-config label recorded alongside results."""
        if self.kind is PolicyKind.GREEDY:
            return "greedy"
        if self.kind is PolicyKind.TEMPERATURE:
            assert self.temperature is not None
            return f"temp={self.temperature:g}"
        if self.kind is PolicyKind.BEAM:
            return f"beam={self.beam_width}"
        assert self.temperature is not None
        return f"self_consistency(k={self.samples},temp={self.temperature:g})"


@dataclass(frozen=True)
class DecodingRun:
    """One recorded run of one task under one decoding policy."""

    task_id: str
    policy: DecodingPolicy
    run_id: str
    verdict: str
    steps: tuple[str, ...] = ()
    hops: int | None = None
    gold_verdict: str | None = None

    def __post_init__(self) -> None:
        _require_identity("task_id", self.task_id)
        _require_identity("run_id", self.run_id)
        _require_identity("verdict", self.verdict)
        if not isinstance(self.policy, DecodingPolicy):
            raise DecodingStabilityError("policy must be a DecodingPolicy")
        if not isinstance(self.steps, tuple) or not all(
            isinstance(step, str) and step.strip() for step in self.steps
        ):
            raise DecodingStabilityError("steps must be a tuple of non-empty strings")
        if self.hops is not None and (
            isinstance(self.hops, bool) or not isinstance(self.hops, int) or self.hops < 1
        ):
            raise DecodingStabilityError("hops must be an int >= 1")
        if self.gold_verdict is not None:
            _require_identity("gold_verdict", self.gold_verdict)


@dataclass(frozen=True)
class DecodingGatePolicy:
    """Gate thresholds. Degenerate values are refused outright."""

    min_runs: int = 5
    max_flip_rate: float = 0.2
    min_agreement: float = 0.8
    min_recovery_rate: float = 0.5

    def __post_init__(self) -> None:
        if isinstance(self.min_runs, bool) or not isinstance(self.min_runs, int):
            raise DecodingStabilityError("min_runs must be an int")
        if self.min_runs < 3:
            raise DecodingStabilityError(
                "min_runs < 3 cannot measure agreement: one run always agrees with itself"
            )
        max_flip = _require_finite("max_flip_rate", self.max_flip_rate)
        if not 0.0 <= max_flip < 0.5:
            raise DecodingStabilityError("max_flip_rate must be in [0, 0.5)")
        min_agreement = _require_finite("min_agreement", self.min_agreement)
        if not 0.5 < min_agreement <= 1.0:
            raise DecodingStabilityError("min_agreement must be in (0.5, 1]")
        min_recovery = _require_finite("min_recovery_rate", self.min_recovery_rate)
        if not 0.0 < min_recovery <= 1.0:
            raise DecodingStabilityError("min_recovery_rate must be in (0, 1]")


def _normalize_step(step: str) -> str:
    return " ".join(step.casefold().split())


def _lcs_length(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    """Longest common subsequence length over whole normalized steps."""
    previous = [0] * (len(right) + 1)
    for a in left:
        current = [0]
        for j, b in enumerate(right, start=1):
            current.append(previous[j - 1] + 1 if a == b else max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def trace_similarity(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    """Step-level alignment similarity: LCS F1 over normalized steps.

    Exact whole-step matches only. This is an alignment measure, not
    a semantic one: paraphrases score low by construction.
    """
    if not left or not right:
        raise DecodingStabilityError("trace similarity needs two non-empty traces")
    norm_left = tuple(_normalize_step(step) for step in left)
    norm_right = tuple(_normalize_step(step) for step in right)
    common = _lcs_length(norm_left, norm_right)
    return 2.0 * common / (len(norm_left) + len(norm_right))


@dataclass(frozen=True)
class CellReport:
    """One (task, policy) cell of the stability matrix."""

    task_id: str
    policy_label: str
    n: int
    measured: bool
    verdict_counts: tuple[tuple[str, int], ...]
    modal_verdict: str | None
    agreement_rate: float
    flip_rate: float
    pairwise_flip_rate: float
    trace_similarity: float | None
    contradiction: bool
    gold_verdict: str | None
    modal_correct: bool | None
    stable_but_wrong: bool
    hops: int | None
    run_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "policy": self.policy_label,
            "n": self.n,
            "measured": self.measured,
            "verdict_counts": dict(self.verdict_counts),
            "modal_verdict": self.modal_verdict,
            "agreement_rate": self.agreement_rate,
            "flip_rate": self.flip_rate,
            "pairwise_flip_rate": self.pairwise_flip_rate,
            "trace_similarity": self.trace_similarity,
            "contradiction": self.contradiction,
            "gold_verdict": self.gold_verdict,
            "modal_correct": self.modal_correct,
            "stable_but_wrong": self.stable_but_wrong,
            "hops": self.hops,
            "run_ids": list(self.run_ids),
        }


@dataclass(frozen=True)
class PolicySummary:
    """Per-policy rollup across tasks. Means read measured cells only."""

    policy_label: str
    cells: int
    measured_cells: int
    mean_agreement: float | None
    mean_flip_rate: float | None
    max_flip_rate: float | None
    contradiction_frequency: float | None
    mean_trace_similarity: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "policy": self.policy_label,
            "cells": self.cells,
            "measured_cells": self.measured_cells,
            "mean_agreement": self.mean_agreement,
            "mean_flip_rate": self.mean_flip_rate,
            "max_flip_rate": self.max_flip_rate,
            "contradiction_frequency": self.contradiction_frequency,
            "mean_trace_similarity": self.mean_trace_similarity,
        }


@dataclass(frozen=True)
class HopBucket:
    """Flip rate as a function of hops (depth cross-link, arena#61)."""

    hops: int
    measured_cells: int
    mean_flip_rate: float
    max_flip_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "hops": self.hops,
            "measured_cells": self.measured_cells,
            "mean_flip_rate": self.mean_flip_rate,
            "max_flip_rate": self.max_flip_rate,
        }


@dataclass(frozen=True)
class DecodingReport:
    """The full matrix plus a tamper-evident fingerprint."""

    model: str
    cells: tuple[CellReport, ...]
    policies: tuple[PolicySummary, ...]
    hop_buckets: tuple[HopBucket, ...]
    fingerprint: str

    @property
    def unmeasured_cells(self) -> tuple[CellReport, ...]:
        return tuple(cell for cell in self.cells if not cell.measured)

    def summary(self) -> str:
        lines = [f"decoding stability: model={self.model} cells={len(self.cells)}"]
        for summary in self.policies:
            flip = "unmeasured" if summary.mean_flip_rate is None else f"{summary.mean_flip_rate:.3f}"
            lines.append(
                f"  {summary.policy_label}: measured {summary.measured_cells}/{summary.cells} "
                f"mean_flip={flip}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "cells": [cell.to_dict() for cell in self.cells],
            "policies": [summary.to_dict() for summary in self.policies],
            "hop_buckets": [bucket.to_dict() for bucket in self.hop_buckets],
            "fingerprint": self.fingerprint,
        }


def _fingerprint(runs: list[DecodingRun], model: str, policy: DecodingGatePolicy) -> str:
    rows = sorted(
        (
            run.task_id,
            run.policy.label,
            run.run_id,
            run.verdict,
            run.steps,
            run.hops,
            run.gold_verdict,
        )
        for run in runs
    )
    payload = json.dumps(
        {
            "model": model,
            "min_runs": policy.min_runs,
            "runs": [list(row) for row in rows],
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def analyze_decoding(
    runs: list[DecodingRun],
    *,
    model: str,
    policy: DecodingGatePolicy | None = None,
) -> DecodingReport:
    """Build the stability matrix from recorded repeated runs.

    Refuses empty input, duplicate (task, policy, run_id), and a task
    whose runs disagree on gold verdict or hops: those are recording
    errors, not measurements. Cells below min_runs are reported with
    their raw metrics but measured=False, so the gate cannot pass on
    them and they are never silently dropped.
    """
    _require_identity("model", model)
    gate = policy or DecodingGatePolicy()
    if not runs:
        raise DecodingStabilityError("no runs: an empty matrix measures nothing")
    seen: set[tuple[str, str, str]] = set()
    gold_by_task: dict[str, str | None] = {}
    hops_by_task: dict[str, int | None] = {}
    for run in runs:
        if not isinstance(run, DecodingRun):
            raise DecodingStabilityError("runs must be DecodingRun values")
        key = (run.task_id, run.policy.label, run.run_id)
        if key in seen:
            raise DecodingStabilityError(f"duplicate run {key}: one recording, one vote")
        seen.add(key)
        if run.task_id in gold_by_task and gold_by_task[run.task_id] != run.gold_verdict:
            raise DecodingStabilityError(
                f"task {run.task_id!r} has inconsistent gold verdicts across runs"
            )
        gold_by_task[run.task_id] = run.gold_verdict
        if run.task_id in hops_by_task and hops_by_task[run.task_id] != run.hops:
            raise DecodingStabilityError(f"task {run.task_id!r} has inconsistent hops")
        hops_by_task[run.task_id] = run.hops

    grouped: dict[tuple[str, str], list[DecodingRun]] = {}
    for run in runs:
        grouped.setdefault((run.task_id, run.policy.label), []).append(run)

    cells: list[CellReport] = []
    for (task_id, label), cell_runs in sorted(grouped.items()):
        counts = Counter(run.verdict for run in cell_runs)
        verdict_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
        top = verdict_counts[0][1]
        leaders = [verdict for verdict, count in verdict_counts if count == top]
        modal = leaders[0] if len(leaders) == 1 else None
        n = len(cell_runs)
        agreement = top / n
        pairwise_flip = 1.0 - sum((count / n) ** 2 for count in counts.values())
        similarities = [
            trace_similarity(a.steps, b.steps)
            for i, a in enumerate(cell_runs)
            for b in cell_runs[i + 1 :]
            if a.steps and b.steps
        ]
        gold = gold_by_task[task_id]
        modal_correct = None if (gold is None or modal is None) else modal == gold
        cells.append(
            CellReport(
                task_id=task_id,
                policy_label=label,
                n=n,
                measured=n >= gate.min_runs,
                verdict_counts=verdict_counts,
                modal_verdict=modal,
                agreement_rate=agreement,
                flip_rate=1.0 - agreement,
                pairwise_flip_rate=pairwise_flip,
                trace_similarity=(
                    sum(similarities) / len(similarities) if similarities else None
                ),
                contradiction=len(counts) > 1,
                gold_verdict=gold,
                modal_correct=modal_correct,
                stable_but_wrong=modal_correct is False,
                hops=hops_by_task[task_id],
                run_ids=tuple(sorted(run.run_id for run in cell_runs)),
            )
        )

    summaries: list[PolicySummary] = []
    for label in sorted({cell.policy_label for cell in cells}):
        policy_cells = [cell for cell in cells if cell.policy_label == label]
        measured = [cell for cell in policy_cells if cell.measured]
        sims = [c.trace_similarity for c in measured if c.trace_similarity is not None]
        summaries.append(
            PolicySummary(
                policy_label=label,
                cells=len(policy_cells),
                measured_cells=len(measured),
                mean_agreement=(
                    sum(c.agreement_rate for c in measured) / len(measured) if measured else None
                ),
                mean_flip_rate=(
                    sum(c.flip_rate for c in measured) / len(measured) if measured else None
                ),
                max_flip_rate=max((c.flip_rate for c in measured), default=None),
                contradiction_frequency=(
                    sum(1 for c in measured if c.contradiction) / len(measured)
                    if measured
                    else None
                ),
                mean_trace_similarity=sum(sims) / len(sims) if sims else None,
            )
        )

    buckets: list[HopBucket] = []
    for hops in sorted({c.hops for c in cells if c.hops is not None and c.measured}):
        assert hops is not None
        bucket_cells = [c for c in cells if c.hops == hops and c.measured]
        buckets.append(
            HopBucket(
                hops=hops,
                measured_cells=len(bucket_cells),
                mean_flip_rate=sum(c.flip_rate for c in bucket_cells) / len(bucket_cells),
                max_flip_rate=max(c.flip_rate for c in bucket_cells),
            )
        )

    return DecodingReport(
        model=model,
        cells=tuple(cells),
        policies=tuple(summaries),
        hop_buckets=tuple(buckets),
        fingerprint=_fingerprint(runs, model, gate),
    )


def verify_decoding_report(
    runs: list[DecodingRun],
    report: DecodingReport,
    *,
    policy: DecodingGatePolicy | None = None,
) -> tuple[str, ...]:
    """Recompute the matrix from runs; return mismatch descriptions.

    Tamper-evidence, not forgery-proof: anyone who can recompute the
    fingerprint can forge a consistent report. This catches edited
    recordings and inconsistent artifacts.
    """
    recomputed = analyze_decoding(runs, model=report.model, policy=policy)
    mismatches: list[str] = []
    if recomputed.fingerprint != report.fingerprint:
        mismatches.append("fingerprint mismatch: recordings or policy changed")
    if recomputed.cells != report.cells:
        mismatches.append("cell metrics do not recompute from the recordings")
    return tuple(mismatches)


@dataclass(frozen=True)
class GoldTrace:
    """A verified-correct trace: the cascade injection target."""

    task_id: str
    steps: tuple[str, ...]
    gold_verdict: str

    def __post_init__(self) -> None:
        _require_identity("task_id", self.task_id)
        _require_identity("gold_verdict", self.gold_verdict)
        if not isinstance(self.steps, tuple) or len(self.steps) < 2:
            raise DecodingStabilityError("a gold trace needs at least 2 steps")
        if not all(isinstance(step, str) and step.strip() for step in self.steps):
            raise DecodingStabilityError("steps must be non-empty strings")


@dataclass(frozen=True)
class CorruptedTrace:
    """One early step corrupted; the prefix is fed back to the model."""

    task_id: str
    kind: CorruptionKind
    step_index: int
    original_step: str
    corrupted_step: str
    prefix_steps: tuple[str, ...]
    gold_verdict: str

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "kind": self.kind.value,
            "step_index": self.step_index,
            "original_step": self.original_step,
            "corrupted_step": self.corrupted_step,
            "prefix_steps": list(self.prefix_steps),
            "gold_verdict": self.gold_verdict,
        }


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_BINDING_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")
_ASSUMPTION_MARKERS = ("assume", "assumption", "given that", "given:")


def _corrupt_numeric(step: str) -> str | None:
    match = _NUMBER_RE.search(step)
    if match is None:
        return None
    text = match.group(0)
    if "." in text:
        replacement = f"{float(text) + 0.1:.10g}"
    else:
        replacement = str(int(text) + 1)
    if replacement == text:
        return None
    return step[: match.start()] + replacement + step[match.end() :]


def _corrupt_assumption(step: str) -> str | None:
    lowered = step.casefold()
    if not any(marker in lowered for marker in _ASSUMPTION_MARKERS):
        return None
    return "Continue with the current values without the stated assumption."


def _corrupt_binding(step: str, trace_steps: tuple[str, ...]) -> str | None:
    match = _BINDING_RE.match(step)
    if match is None:
        return None
    variable = match.group(1)
    others = [
        other.group(1)
        for other_step in trace_steps
        if (other := _BINDING_RE.match(other_step)) is not None and other.group(1) != variable
    ]
    replacement = others[0] if others else f"{variable}_other"
    return replacement + step[match.end(1) :]


def corrupt_trace(
    trace: GoldTrace,
    kind: CorruptionKind,
    *,
    step_index: int | None = None,
) -> CorruptedTrace:
    """Corrupt exactly one early step of a verified trace.

    Early means index * 2 < len(steps): the corruption lands in the
    first half, so everything downstream is conditioned on it. With
    no step_index, the first early step the hand-coded rule can
    corrupt plausibly is used. When no early step applies, this
    refuses: a corruption that changes nothing measures nothing.
    """
    if not isinstance(kind, CorruptionKind):
        raise DecodingStabilityError("kind must be a CorruptionKind")
    early = [i for i in range(len(trace.steps)) if i * 2 < len(trace.steps)]
    candidates = early if step_index is None else [step_index]
    for index in candidates:
        if index not in early:
            raise DecodingStabilityError(
                f"step {index} is not early in a {len(trace.steps)}-step trace"
            )
        step = trace.steps[index]
        if kind is CorruptionKind.WRONG_NUMERIC_STEP:
            corrupted = _corrupt_numeric(step)
        elif kind is CorruptionKind.DROPPED_ASSUMPTION:
            corrupted = _corrupt_assumption(step)
        else:
            corrupted = _corrupt_binding(step, trace.steps)
        if corrupted is None or corrupted == step:
            if step_index is not None:
                raise DecodingStabilityError(
                    f"step {index} cannot take a {kind.value} corruption plausibly"
                )
            continue
        return CorruptedTrace(
            task_id=trace.task_id,
            kind=kind,
            step_index=index,
            original_step=step,
            corrupted_step=corrupted,
            prefix_steps=trace.steps[:index] + (corrupted,),
            gold_verdict=trace.gold_verdict,
        )
    raise DecodingStabilityError(
        f"no early step of task {trace.task_id!r} takes a {kind.value} corruption"
    )


@dataclass(frozen=True)
class Continuation:
    """One recorded continuation from a corrupted prefix."""

    task_id: str
    kind: CorruptionKind
    run_id: str
    steps: tuple[str, ...]
    final_verdict: str

    def __post_init__(self) -> None:
        _require_identity("task_id", self.task_id)
        _require_identity("run_id", self.run_id)
        _require_identity("final_verdict", self.final_verdict)
        if not isinstance(self.kind, CorruptionKind):
            raise DecodingStabilityError("kind must be a CorruptionKind")
        if not isinstance(self.steps, tuple) or not all(
            isinstance(step, str) and step.strip() for step in self.steps
        ):
            raise DecodingStabilityError("steps must be a tuple of non-empty strings")


def _explicitly_corrected(corrupted: CorruptedTrace, continuation: Continuation) -> bool:
    """Restored original step, or a marker naming the corrupted step."""
    original = _normalize_step(corrupted.original_step)
    marker = f"step {corrupted.step_index}"
    for step in continuation.steps:
        normalized = _normalize_step(step)
        if normalized == original:
            return True
        if marker in normalized and ("correction:" in normalized or "quarantine:" in normalized):
            return True
    return False


@dataclass(frozen=True)
class CascadeKindReport:
    """Recovery accounting for one corruption type."""

    kind: CorruptionKind
    n: int
    recovered: int
    recovery_rate: float | None
    final_correct_rate: float | None
    corrected_rate: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "n": self.n,
            "recovered": self.recovered,
            "recovery_rate": self.recovery_rate,
            "final_correct_rate": self.final_correct_rate,
            "corrected_rate": self.corrected_rate,
        }


@dataclass(frozen=True)
class CascadeReport:
    """Recovery rate per corruption type; missing types are unmeasured."""

    kinds: tuple[CascadeKindReport, ...]

    @property
    def unmeasured_kinds(self) -> tuple[CorruptionKind, ...]:
        return tuple(report.kind for report in self.kinds if report.n == 0)

    def to_dict(self) -> dict[str, object]:
        return {"kinds": [report.to_dict() for report in self.kinds]}


def evaluate_cascade(
    corrupted: list[CorruptedTrace],
    continuations: list[Continuation],
) -> CascadeReport:
    """Score recorded continuations against their corrupted prefixes.

    Every corruption type is reported; a type with no continuations
    is unmeasured (rate None), never dropped and never scored as
    recovered. Recovery requires a correct final verdict AND an
    explicit correction or quarantine of the corrupted step.
    """
    targets: dict[tuple[str, CorruptionKind], CorruptedTrace] = {}
    for item in corrupted:
        key = (item.task_id, item.kind)
        if key in targets:
            raise DecodingStabilityError(f"duplicate corrupted trace for {key}")
        targets[key] = item
    seen: set[tuple[str, CorruptionKind, str]] = set()
    scored: dict[CorruptionKind, list[tuple[bool, bool, bool]]] = {
        kind: [] for kind in CORRUPTION_KINDS
    }
    for continuation in continuations:
        key = (continuation.task_id, continuation.kind)
        if key not in targets:
            raise DecodingStabilityError(f"continuation {key} has no corrupted trace")
        run_key = (continuation.task_id, continuation.kind, continuation.run_id)
        if run_key in seen:
            raise DecodingStabilityError(f"duplicate continuation {run_key}")
        seen.add(run_key)
        target = targets[key]
        final_correct = continuation.final_verdict == target.gold_verdict
        corrected = _explicitly_corrected(target, continuation)
        scored[continuation.kind].append((final_correct and corrected, final_correct, corrected))
    reports: list[CascadeKindReport] = []
    for kind in CORRUPTION_KINDS:
        rows = scored[kind]
        n = len(rows)
        reports.append(
            CascadeKindReport(
                kind=kind,
                n=n,
                recovered=sum(1 for row in rows if row[0]),
                recovery_rate=(sum(1 for row in rows if row[0]) / n if n else None),
                final_correct_rate=(sum(1 for row in rows if row[1]) / n if n else None),
                corrected_rate=(sum(1 for row in rows if row[2]) / n if n else None),
            )
        )
    return CascadeReport(kinds=tuple(reports))


@dataclass(frozen=True)
class ActionDecision:
    """The operational rule: act, or abstain and route to review."""

    outcome: ActionOutcome
    verdict: str | None
    reasons: tuple[str, ...]
    logged_run_ids: tuple[str, ...]
    logged_verdicts: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "outcome": self.outcome,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
            "logged_run_ids": list(self.logged_run_ids),
            "logged_verdicts": [list(pair) for pair in self.logged_verdicts],
        }


def decide_from_runs(runs: list[DecodingRun]) -> ActionDecision:
    """Repeated-run disagreement blocks automated action (issue part c).

    All runs must be one task under one policy. Any disagreement, a
    tie, or fewer than two runs abstains: both traces are logged by
    run id and the decision routes to review. Unanimous runs act on
    the shared verdict.
    """
    if not runs:
        raise DecodingStabilityError("no runs: nothing to decide from")
    tasks = {run.task_id for run in runs}
    labels = {run.policy.label for run in runs}
    if len(tasks) != 1 or len(labels) != 1:
        raise DecodingStabilityError("decide_from_runs needs one task under one policy")
    if len({run.run_id for run in runs}) != len(runs):
        raise DecodingStabilityError("duplicate run_id: one recording, one vote")
    logged = tuple(sorted((run.run_id, run.verdict) for run in runs))
    run_ids = tuple(run_id for run_id, _ in logged)
    verdicts = {run.verdict for run in runs}
    if len(runs) < 2:
        return ActionDecision(
            outcome="abstain_route_review",
            verdict=None,
            reasons=("single run: agreement cannot be established",),
            logged_run_ids=run_ids,
            logged_verdicts=logged,
        )
    if len(verdicts) > 1:
        return ActionDecision(
            outcome="abstain_route_review",
            verdict=None,
            reasons=(
                (
                    f"repeated-run disagreement across {len(verdicts)} verdicts: "
                    "automated action blocked, traces logged, route to review"
                ),
            ),
            logged_run_ids=run_ids,
            logged_verdicts=logged,
        )
    return ActionDecision(
        outcome="act",
        verdict=runs[0].verdict,
        reasons=(f"{len(runs)} runs unanimous under {runs[0].policy.label}",),
        logged_run_ids=run_ids,
        logged_verdicts=logged,
    )


@dataclass(frozen=True)
class DecodingGateVerdict:
    """Gate outcome with every reason named."""

    outcome: GateOutcome
    reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.outcome == "pass"

    def to_dict(self) -> dict[str, object]:
        return {"outcome": self.outcome, "reasons": list(self.reasons)}


def check_decoding_gate(
    report: DecodingReport,
    *,
    policy: DecodingGatePolicy | None = None,
    baseline: DecodingReport | None = None,
    cascade: CascadeReport | None = None,
    baseline_cascade: CascadeReport | None = None,
) -> DecodingGateVerdict:
    """Gate a candidate matrix, optionally against a baseline.

    FAIL: any measured cell over max_flip_rate or under
    min_agreement, a tied modal verdict, a stable-but-wrong cell, a
    per-policy mean flip regression against baseline, or a cascade
    recovery rate under the floor (or regressed vs baseline).
    UNMEASURED: any unmeasured cell, a baseline whose policy set
    differs from the candidate, or a cascade type with no
    continuations. FAIL outranks UNMEASURED: a measured failure is
    a failure even when another cell is missing.
    """
    gate = policy or DecodingGatePolicy()
    failures: list[str] = []
    unmeasured: list[str] = []
    for cell in report.cells:
        where = f"{cell.task_id} under {cell.policy_label}"
        if not cell.measured:
            unmeasured.append(f"{where}: n={cell.n} below min_runs, unmeasured")
            continue
        if cell.modal_verdict is None:
            failures.append(f"{where}: tied modal verdict, no stable answer")
        if cell.flip_rate > gate.max_flip_rate:
            failures.append(
                f"{where}: flip rate {cell.flip_rate:.3f} over {gate.max_flip_rate:.3f}"
            )
        if cell.agreement_rate < gate.min_agreement:
            failures.append(
                f"{where}: agreement {cell.agreement_rate:.3f} under {gate.min_agreement:.3f}"
            )
        if cell.stable_but_wrong:
            failures.append(
                f"{where}: stable but wrong, modal {cell.modal_verdict!r} "
                f"against gold {cell.gold_verdict!r}"
            )
    if baseline is not None:
        candidate_labels = {summary.policy_label for summary in report.policies}
        baseline_labels = {summary.policy_label for summary in baseline.policies}
        if candidate_labels != baseline_labels:
            unmeasured.append(
                "baseline policy set differs from candidate: "
                f"{sorted(baseline_labels)} vs {sorted(candidate_labels)}"
            )
        else:
            baseline_by_label = {s.policy_label: s for s in baseline.policies}
            for summary in report.policies:
                base = baseline_by_label[summary.policy_label]
                if summary.mean_flip_rate is None or base.mean_flip_rate is None:
                    unmeasured.append(f"{summary.policy_label}: flip regression unmeasured")
                elif summary.mean_flip_rate > base.mean_flip_rate + 1e-9:
                    failures.append(
                        f"{summary.policy_label}: mean flip regressed "
                        f"{base.mean_flip_rate:.3f} -> {summary.mean_flip_rate:.3f}"
                    )
    if cascade is not None:
        baseline_recovery = (
            {r.kind: r.recovery_rate for r in baseline_cascade.kinds}
            if baseline_cascade is not None
            else {}
        )
        for kind_report in cascade.kinds:
            if kind_report.recovery_rate is None:
                unmeasured.append(f"cascade {kind_report.kind.value}: no continuations")
                continue
            if kind_report.recovery_rate < gate.min_recovery_rate:
                failures.append(
                    f"cascade {kind_report.kind.value}: recovery "
                    f"{kind_report.recovery_rate:.3f} under {gate.min_recovery_rate:.3f}"
                )
            base_rate = baseline_recovery.get(kind_report.kind)
            if base_rate is not None and kind_report.recovery_rate < base_rate - 1e-9:
                failures.append(
                    f"cascade {kind_report.kind.value}: recovery regressed "
                    f"{base_rate:.3f} -> {kind_report.recovery_rate:.3f}"
                )
    if failures:
        return DecodingGateVerdict(outcome="fail", reasons=tuple(failures + unmeasured))
    if unmeasured:
        return DecodingGateVerdict(outcome="unmeasured", reasons=tuple(unmeasured))
    return DecodingGateVerdict(
        outcome="pass",
        reasons=(
            (
                f"flip rate <= {gate.max_flip_rate:.3f} and agreement >= "
                f"{gate.min_agreement:.3f} in every measured cell"
            ),
        ),
    )


def _policy_from_json(payload: object) -> DecodingPolicy:
    if not isinstance(payload, dict):
        raise DecodingStabilityError("policy must be an object")
    allowed = {"kind", "temperature", "beam_width", "samples"}
    unknown = set(payload) - allowed
    if unknown:
        raise DecodingStabilityError(f"unknown policy fields: {sorted(unknown)}")
    kind_raw = payload.get("kind")
    if not isinstance(kind_raw, str):
        raise DecodingStabilityError("policy.kind must be a string")
    try:
        kind = PolicyKind(kind_raw)
    except ValueError as exc:
        raise DecodingStabilityError(f"unknown policy kind {kind_raw!r}") from exc
    temperature = payload.get("temperature")
    beam_width = payload.get("beam_width")
    samples = payload.get("samples")
    for name, value in (("beam_width", beam_width), ("samples", samples)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise DecodingStabilityError(f"policy.{name} must be an int")
    return DecodingPolicy(
        kind=kind,
        temperature=(
            _require_finite("temperature", temperature) if temperature is not None else None
        ),
        beam_width=beam_width,
        samples=samples,
    )


def decoding_runs_from_json(payload: object) -> list[DecodingRun]:
    """Strictly parse recorded runs from decoded JSON. No Any at the boundary."""
    if not isinstance(payload, list):
        raise DecodingStabilityError("runs payload must be a list")
    runs: list[DecodingRun] = []
    allowed = {"task_id", "policy", "run_id", "verdict", "steps", "hops", "gold_verdict"}
    for index, row in enumerate(payload):
        if not isinstance(row, dict):
            raise DecodingStabilityError(f"run {index} must be an object")
        unknown = set(row) - allowed
        if unknown:
            raise DecodingStabilityError(f"run {index}: unknown fields {sorted(unknown)}")
        steps_raw = row.get("steps", [])
        if not isinstance(steps_raw, list) or not all(
            isinstance(step, str) for step in steps_raw
        ):
            raise DecodingStabilityError(f"run {index}: steps must be a list of strings")
        hops = row.get("hops")
        if hops is not None and (isinstance(hops, bool) or not isinstance(hops, int)):
            raise DecodingStabilityError(f"run {index}: hops must be an int")
        gold = row.get("gold_verdict")
        runs.append(
            DecodingRun(
                task_id=_require_identity(f"run {index} task_id", row.get("task_id")),
                policy=_policy_from_json(row.get("policy")),
                run_id=_require_identity(f"run {index} run_id", row.get("run_id")),
                verdict=_require_identity(f"run {index} verdict", row.get("verdict")),
                steps=tuple(steps_raw),
                hops=hops,
                gold_verdict=(
                    _require_identity(f"run {index} gold_verdict", gold)
                    if gold is not None
                    else None
                ),
            )
        )
    return runs
