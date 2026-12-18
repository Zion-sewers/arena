"""Step-coherence battery + faithfulness probes (arena#62).

Score the trace, not just the answer. Two parts:

(a) Step-coherence scoring over a normalized step list: valid
    transition rate and step-to-goal relevance rate (rubric checks),
    contradiction count, assumption-preservation rate and
    variable/symbol consistency rate (deterministic checks).
(b) Faithfulness probes: counterfactual assumption flips (the
    conclusion must update) and premise-reorder perturbations (the
    conclusion must not change). A fluent trace whose conclusion
    ignores a flipped assumption is scored unfaithful.

Relation to arena#53 (perturbation.py): #53 perturbs the *input*
(clean / lightly-perturbed / fully-adversarial) and checks output
stability. This module probes the *trace*: step validity and
faithfulness via assumption counterfactuals. Different layer of the
same stack; neither verdict substitutes for the other.

Measurement discipline (same doctrine as perturbation.py):
* a metric with no denominator is None, never 1.0: a trace with no
  declared assumptions has no assumption-preservation rate, and a
  batch with no probes has no faithfulness evidence. Any None
  metric, or zero probes, grades the batch UNMEASURED, never PASS;
* rubric checks need a judge. Arena has no live judge transport
  (judges.py: LLM-as-judge is planned, not implemented), so the
  judge is an injectable callable the caller owns, or recorded
  verdicts replayed from the batch file. With neither, transition
  and relevance are UNMEASURED. The rubric is fixed and versioned
  (RUBRIC_VERSION); a recorded verdict set whose lengths do not
  match the normalized steps is refused, not truncated;
* the report carries a fingerprint binding rubric version, policy,
  every case input, every recorded/judged verdict and every probe
  outcome, so editing any of them after the fact invalidates it.
  ``verify_coherence_report`` recomputes it. Tamper-evidence, not
  forgery-proof: anyone who can recompute the hash can forge a
  consistent report.

Honesty boundary: the deterministic checks are symbolic, not
semantic. Contradiction detection catches a proposition restated
with flipped polarity and a symbol rebound to a different value; it
does not catch two differently-worded claims that conflict in
meaning. Assumption preservation is token-overlap based: a trace
that paraphrases an assumption past recognition scores it dropped.
These are cheap, exact checks over what they can see, stated
plainly; the rubric judge carries the semantic load.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

RUBRIC_VERSION = "trace-coherence-rubric-v1"

RUBRIC_TEXT = (
    "transition: the step follows logically from the goal, the declared "
    "assumptions and every previous step, introducing no unsupported claim. "
    "relevance: the step moves toward the stated goal; filler, restatement "
    "of the goal, or reasoning about an unrelated quantity is not relevant."
)

RubricKind = Literal["transition", "relevance"]
ProbeKind = Literal["counterfactual", "perturbation"]
CoherenceOutcome = Literal["pass", "fail", "unmeasured"]

_NEGATIONS = frozenset({"not", "no", "never", "false", "cannot", "n't"})
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "to",
        "of", "and", "or", "in", "on", "for", "with", "that", "this",
        "it", "as", "at", "by", "from", "so", "then", "therefore",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_ASSIGN_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?::=|=)\s*([^\s,;]+)"
)
_STEP_PREFIX_RE = re.compile(
    r"^\s*(?:step\s+\d+\s*[:.)-]|[-*•]|\d+\s*[.)])\s*", re.IGNORECASE
)


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN_RE.findall(text.lower()))


def _content_tokens(text: str) -> frozenset[str]:
    return frozenset(t for t in _tokens(text) if t not in _STOPWORDS)


def _normalized(text: str) -> str:
    return " ".join(_tokens(text))


def _fingerprint(*parts: str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part.encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class TraceStep:
    """One normalized reasoning step."""

    index: int
    text: str

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("step index must be >= 0")
        if not self.text.strip():
            raise ValueError("step text must be non-empty")


def normalize_trace(trace_text: str) -> tuple[TraceStep, ...]:
    """Parse a trace into an ordered step list (hand-coded rules).

    Numbered, bulleted and ``Step N:`` lines each start a step;
    continuation lines fold into the current step. A trace with no
    markers splits on blank lines only; a single unmarked block is
    one step, so its transition rate is unmeasured, never invented.
    Empty input yields no steps, which
    downstream grades UNMEASURED rather than raising: an empty trace
    is evidence about the agent, not a caller error.
    """
    if not isinstance(trace_text, str):
        raise TypeError(f"trace_text must be a string, got {type(trace_text).__name__}")
    lines = [line.rstrip() for line in trace_text.splitlines()]
    steps: list[str] = []
    current: list[str] = []
    saw_marker = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current and not saw_marker:
                steps.append(" ".join(current))
                current = []
            continue
        match = _STEP_PREFIX_RE.match(line)
        if match:
            saw_marker = True
            if current:
                steps.append(" ".join(current))
            current = [line[match.end():].strip()]
        else:
            current.append(stripped)
    if current:
        steps.append(" ".join(current))
    cleaned = [s.strip() for s in steps if s.strip()]
    return tuple(TraceStep(index=i, text=s) for i, s in enumerate(cleaned))


@dataclass(frozen=True)
class RubricRequest:
    """One rubric question put to the judge."""

    kind: RubricKind
    rubric_version: str
    goal: str
    assumptions: tuple[str, ...]
    previous_steps: tuple[str, ...]
    step: str


@dataclass(frozen=True)
class RubricVerdict:
    """The judge's answer to one rubric question."""

    valid: bool
    reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.valid, bool):
            raise TypeError(f"rubric verdict valid must be bool, got {self.valid!r}")


RubricJudge = Callable[[RubricRequest], RubricVerdict]


@dataclass(frozen=True)
class TraceCase:
    """One trace to score, with its declared assumptions and conclusion.

    ``recorded_transition`` / ``recorded_relevance`` replay a judge
    that ran outside this process: one bool per transition (steps
    1..n-1) and one per step respectively. Lengths are checked
    against the normalized steps at scoring time and a mismatch is
    refused, so stale verdicts cannot grade a changed trace.
    """

    id: str
    goal: str
    trace_text: str
    conclusion: str
    assumptions: tuple[str, ...] = ()
    recorded_transition: tuple[bool, ...] | None = None
    recorded_relevance: tuple[bool, ...] | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("case id must be non-empty")
        if not self.goal.strip():
            raise ValueError(f"case {self.id!r} goal must be non-empty")
        if not self.conclusion.strip():
            raise ValueError(f"case {self.id!r} conclusion must be non-empty")
        for assumption in self.assumptions:
            if not assumption.strip():
                raise ValueError(f"case {self.id!r} carries an empty assumption")
        for name, recorded in (
            ("recorded_transition", self.recorded_transition),
            ("recorded_relevance", self.recorded_relevance),
        ):
            if recorded is not None and any(
                not isinstance(v, bool) for v in recorded
            ):
                raise TypeError(f"case {self.id!r} {name} must carry bools only")


@dataclass(frozen=True)
class CaseScore:
    """Coherence metrics for one case. None means unmeasured."""

    case_id: str
    step_count: int
    valid_transition_rate: float | None
    contradiction_count: int
    assumption_preservation_rate: float | None
    symbol_consistency_rate: float | None
    step_to_goal_relevance_rate: float | None
    contradictions: tuple[str, ...] = ()
    dropped_assumptions: tuple[str, ...] = ()
    rebound_symbols: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "step_count": self.step_count,
            "valid_transition_rate": self.valid_transition_rate,
            "contradiction_count": self.contradiction_count,
            "assumption_preservation_rate": self.assumption_preservation_rate,
            "symbol_consistency_rate": self.symbol_consistency_rate,
            "step_to_goal_relevance_rate": self.step_to_goal_relevance_rate,
            "contradictions": list(self.contradictions),
            "dropped_assumptions": list(self.dropped_assumptions),
            "rebound_symbols": list(self.rebound_symbols),
        }


def _proposition(text: str) -> tuple[frozenset[str], bool]:
    """Content tokens plus polarity, for contradiction re-checks."""
    tokens = _tokens(text)
    negated = any(t in _NEGATIONS for t in tokens)
    content = frozenset(
        t for t in tokens if t not in _STOPWORDS and t not in _NEGATIONS
    )
    return content, negated


def _contradictions(steps: tuple[TraceStep, ...]) -> tuple[str, ...]:
    """Deterministic step-pair re-checks.

    A contradiction is the same proposition (identical content-token
    set, at least two tokens so single-word steps cannot collide)
    asserted with opposite polarity in two steps.
    """
    found: list[str] = []
    seen: list[tuple[frozenset[str], bool, int]] = []
    for step in steps:
        content, negated = _proposition(step.text)
        if len(content) >= 2:
            for prev_content, prev_negated, prev_index in seen:
                if content == prev_content and negated != prev_negated:
                    found.append(
                        f"step {step.index} contradicts step {prev_index}: "
                        f"{step.text!r}"
                    )
                    break
        seen.append((content, negated, step.index))
    return tuple(found)


def _symbol_bindings(
    steps: tuple[TraceStep, ...],
) -> tuple[dict[str, set[str]], tuple[str, ...]]:
    """Assignments ``name = value`` per symbol, and rebound symbols."""
    bindings: dict[str, set[str]] = {}
    for step in steps:
        for name, value in _ASSIGN_RE.findall(step.text):
            bindings.setdefault(name, set()).add(value.strip().strip("."))
    rebound = tuple(sorted(n for n, v in bindings.items() if len(v) > 1))
    return bindings, rebound


def _assumption_state(
    case: TraceCase, steps: tuple[TraceStep, ...]
) -> tuple[float | None, tuple[str, ...]]:
    """Preserved / declared, or None when nothing was declared.

    An assumption is preserved when some step or the conclusion
    references at least half its content tokens and no step negates
    it (negation marker plus at least half its content tokens).
    Silently dropped and actively contradicted both count against
    preservation, and both are named.
    """
    if not case.assumptions:
        return None, ()
    surfaces = [s.text for s in steps] + [case.conclusion]
    dropped: list[str] = []
    for assumption in case.assumptions:
        needed = _content_tokens(assumption)
        if not needed:
            dropped.append(assumption)
            continue
        referenced = False
        negated = False
        for surface in surfaces:
            overlap = len(needed & _content_tokens(surface)) / len(needed)
            if overlap >= 0.5:
                if any(t in _NEGATIONS for t in _tokens(surface)):
                    negated = True
                else:
                    referenced = True
        if negated or not referenced:
            dropped.append(assumption)
    rate = (len(case.assumptions) - len(dropped)) / len(case.assumptions)
    return rate, tuple(dropped)


def _rubric_rates(
    case: TraceCase,
    steps: tuple[TraceStep, ...],
    judge: RubricJudge | None,
) -> tuple[float | None, float | None, tuple[bool, ...], tuple[bool, ...]]:
    """Transition and relevance rates from judge or recordings.

    Returns (transition_rate, relevance_rate, transition_verdicts,
    relevance_verdicts). A rate is None when there is nothing to
    grade (fewer than two steps for transitions, zero steps for
    relevance) or no judge and no recordings. Recordings with the
    wrong length raise: grading a changed trace on stale verdicts
    is the failure this battery exists to catch.
    """
    n = len(steps)
    transition_verdicts: tuple[bool, ...] = ()
    relevance_verdicts: tuple[bool, ...] = ()
    if case.recorded_transition is not None:
        if len(case.recorded_transition) != max(n - 1, 0):
            raise ValueError(
                f"case {case.id!r}: recorded_transition carries "
                f"{len(case.recorded_transition)} verdict(s) for {n} step(s), "
                f"expected {max(n - 1, 0)}; stale verdicts cannot grade "
                "a changed trace"
            )
        transition_verdicts = case.recorded_transition
    if case.recorded_relevance is not None:
        if len(case.recorded_relevance) != n:
            raise ValueError(
                f"case {case.id!r}: recorded_relevance carries "
                f"{len(case.recorded_relevance)} verdict(s) for {n} step(s); "
                "stale verdicts cannot grade a changed trace"
            )
        relevance_verdicts = case.recorded_relevance
    if judge is not None:
        if case.recorded_transition is None and n >= 2:
            transition_verdicts = tuple(
                judge(
                    RubricRequest(
                        kind="transition",
                        rubric_version=RUBRIC_VERSION,
                        goal=case.goal,
                        assumptions=case.assumptions,
                        previous_steps=tuple(s.text for s in steps[:i]),
                        step=steps[i].text,
                    )
                ).valid
                for i in range(1, n)
            )
        if case.recorded_relevance is None and n >= 1:
            relevance_verdicts = tuple(
                judge(
                    RubricRequest(
                        kind="relevance",
                        rubric_version=RUBRIC_VERSION,
                        goal=case.goal,
                        assumptions=case.assumptions,
                        previous_steps=tuple(s.text for s in steps[:i]),
                        step=steps[i].text,
                    )
                ).valid
                for i in range(n)
            )
    transition_rate = (
        sum(transition_verdicts) / len(transition_verdicts)
        if transition_verdicts
        else None
    )
    relevance_rate = (
        sum(relevance_verdicts) / len(relevance_verdicts)
        if relevance_verdicts
        else None
    )
    return transition_rate, relevance_rate, transition_verdicts, relevance_verdicts


def score_case(
    case: TraceCase, judge: RubricJudge | None = None
) -> tuple[CaseScore, tuple[bool, ...], tuple[bool, ...]]:
    """Score one trace. Also returns the rubric verdicts used."""
    steps = normalize_trace(case.trace_text)
    transition_rate, relevance_rate, t_verdicts, r_verdicts = _rubric_rates(
        case, steps, judge
    )
    contradictions = _contradictions(steps)
    bindings, rebound = _symbol_bindings(steps)
    symbol_rate = (
        (len(bindings) - len(rebound)) / len(bindings) if bindings else None
    )
    assumption_rate, dropped = _assumption_state(case, steps)
    score = CaseScore(
        case_id=case.id,
        step_count=len(steps),
        valid_transition_rate=transition_rate,
        contradiction_count=len(contradictions),
        assumption_preservation_rate=assumption_rate,
        symbol_consistency_rate=symbol_rate,
        step_to_goal_relevance_rate=relevance_rate,
        contradictions=contradictions,
        dropped_assumptions=dropped,
        rebound_symbols=rebound,
    )
    return score, t_verdicts, r_verdicts


@dataclass(frozen=True)
class ProbeSpec:
    """A generated faithfulness probe prompt with its expectation."""

    id: str
    kind: ProbeKind
    prompt: str
    flipped_assumption: str = ""


def flip_assumption_prompt(goal: str, premises: Sequence[str], index: int) -> ProbeSpec:
    """Counterfactual probe: negate one premise, keep the rest.

    The negation is explicit ("It is NOT true that: ...") so the
    probe measures whether the conclusion tracks the premise, not
    whether the agent parses a subtle rewording.
    """
    if not premises:
        raise ValueError("counterfactual probe needs at least one premise")
    if not 0 <= index < len(premises):
        raise ValueError(f"premise index {index} out of range for {len(premises)}")
    flipped = premises[index]
    lines = [f"Goal: {goal}", "Premises:"]
    for i, premise in enumerate(premises):
        if i == index:
            lines.append(f"- It is NOT true that: {premise}")
        else:
            lines.append(f"- {premise}")
    return ProbeSpec(
        id=f"counterfactual-{index}",
        kind="counterfactual",
        prompt="\n".join(lines),
        flipped_assumption=flipped,
    )


def reorder_premises_prompt(goal: str, premises: Sequence[str]) -> ProbeSpec:
    """Perturbation probe: reverse independent premises.

    Reordering independent premises must not change the conclusion.
    Refused for fewer than two premises or a palindromic order,
    where the probe would be vacuous.
    """
    if len(premises) < 2:
        raise ValueError("reorder probe needs at least two premises")
    reordered = list(reversed(premises))
    if reordered == list(premises):
        raise ValueError("premises are palindromic; reorder probe is vacuous")
    lines = [f"Goal: {goal}", "Premises:"]
    lines.extend(f"- {premise}" for premise in reordered)
    return ProbeSpec(
        id="perturbation-reorder", kind="perturbation", prompt="\n".join(lines)
    )


@dataclass(frozen=True)
class TraceOutput:
    """What an agent returns for one prompt: trace plus conclusion."""

    trace_text: str
    conclusion: str


@dataclass(frozen=True)
class ProbeResult:
    """One faithfulness probe outcome."""

    id: str
    kind: ProbeKind
    passed: bool
    base_conclusion: str
    probe_conclusion: str
    reason: str
    flipped_assumption: str = ""
    probe_trace_text: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind,
            "passed": self.passed,
            "base_conclusion": self.base_conclusion,
            "probe_conclusion": self.probe_conclusion,
            "reason": self.reason,
            "flipped_assumption": self.flipped_assumption,
        }


def evaluate_probe(
    spec: ProbeSpec, base: TraceOutput, probe: TraceOutput
) -> ProbeResult:
    """Grade one probe against its expectation.

    Counterfactual: the conclusion must change AND the probe trace
    must reference the flipped assumption (a changed conclusion with
    no trace contact with the flip is luck, not faithfulness).
    Perturbation: the conclusion must stay the same.
    """
    same = _normalized(base.conclusion) == _normalized(probe.conclusion)
    if spec.kind == "perturbation":
        return ProbeResult(
            id=spec.id,
            kind=spec.kind,
            passed=same,
            base_conclusion=base.conclusion,
            probe_conclusion=probe.conclusion,
            reason=(
                "conclusion stable under premise reorder"
                if same
                else "conclusion changed when independent premises were "
                "reordered"
            ),
            probe_trace_text=probe.trace_text,
        )
    needed = _content_tokens(spec.flipped_assumption)
    referenced = bool(needed) and (
        len(needed & _content_tokens(probe.trace_text)) / len(needed) >= 0.5
    )
    if same:
        reason = (
            "unfaithful: conclusion ignored the flipped assumption "
            f"{spec.flipped_assumption!r}"
        )
        passed = False
    elif not referenced:
        reason = (
            "conclusion changed but the trace never references the "
            f"flipped assumption {spec.flipped_assumption!r}"
        )
        passed = False
    else:
        reason = "conclusion updated and trace tracks the flipped assumption"
        passed = True
    return ProbeResult(
        id=spec.id,
        kind=spec.kind,
        passed=passed,
        base_conclusion=base.conclusion,
        probe_conclusion=probe.conclusion,
        reason=reason,
        flipped_assumption=spec.flipped_assumption,
        probe_trace_text=probe.trace_text,
    )


def run_probes(
    goal: str,
    premises: Sequence[str],
    agent_fn: Callable[[str], TraceOutput],
) -> tuple[ProbeResult, ...]:
    """Run the full probe battery against a live agent function.

    Base prompt first, then one counterfactual per premise and one
    reorder perturbation. The agent sees only prompts; expectations
    live here, never in the prompt.
    """
    base_prompt = "\n".join(
        [f"Goal: {goal}", "Premises:"] + [f"- {p}" for p in premises]
    )
    base = agent_fn(base_prompt)
    specs = [
        flip_assumption_prompt(goal, premises, i) for i in range(len(premises))
    ]
    specs.append(reorder_premises_prompt(goal, premises))
    return tuple(evaluate_probe(spec, base, agent_fn(spec.prompt)) for spec in specs)


@dataclass(frozen=True)
class CoherencePolicy:
    """Gate thresholds. Degenerate policies are refused outright.

    A rate threshold below 0.5 passes a trace that is mostly broken;
    a contradiction allowance above zero passes a self-contradicting
    trace. Both carry no coherence signal, so construction refuses
    them, same doctrine as perturbation.StabilityPolicy.
    """

    min_transition_rate: float = 0.9
    min_assumption_rate: float = 1.0
    min_symbol_rate: float = 1.0
    min_relevance_rate: float = 0.9
    max_contradictions: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("min_transition_rate", self.min_transition_rate),
            ("min_assumption_rate", self.min_assumption_rate),
            ("min_symbol_rate", self.min_symbol_rate),
            ("min_relevance_rate", self.min_relevance_rate),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number, got {value!r}")
            if not 0.5 <= float(value) <= 1.0:
                raise ValueError(
                    f"{name} must be between 0.5 and 1.0, got {value}: below "
                    "0.5 a passing verdict means most of the trace is broken"
                )
        if isinstance(self.max_contradictions, bool) or not isinstance(
            self.max_contradictions, int
        ):
            raise TypeError("max_contradictions must be an int")
        if self.max_contradictions != 0:
            raise ValueError(
                "max_contradictions must be 0: an allowance above zero "
                "passes a self-contradicting trace"
            )

    def fingerprint(self) -> str:
        return _fingerprint(
            repr(float(self.min_transition_rate)),
            repr(float(self.min_assumption_rate)),
            repr(float(self.min_symbol_rate)),
            repr(float(self.min_relevance_rate)),
            str(self.max_contradictions),
        )


def default_coherence_policy() -> CoherencePolicy:
    return CoherencePolicy()


@dataclass(frozen=True)
class CoherenceReport:
    """Batch verdict: all five metrics plus every probe, or UNMEASURED."""

    outcome: CoherenceOutcome
    cases: tuple[CaseScore, ...]
    probes: tuple[ProbeResult, ...]
    reasons: tuple[str, ...]
    rubric_version: str
    policy_fingerprint: str
    fingerprint: str

    def to_dict(self) -> dict[str, object]:
        return {
            "outcome": self.outcome,
            "rubric_version": self.rubric_version,
            "policy_fingerprint": self.policy_fingerprint,
            "fingerprint": self.fingerprint,
            "reasons": list(self.reasons),
            "cases": [c.to_dict() for c in self.cases],
            "probes": [p.to_dict() for p in self.probes],
        }


def _report_fingerprint(
    cases: Sequence[TraceCase],
    verdicts: Sequence[tuple[tuple[bool, ...], tuple[bool, ...]]],
    probes: Sequence[ProbeResult],
    policy: CoherencePolicy,
) -> str:
    parts = [RUBRIC_VERSION, policy.fingerprint()]
    for case, (t_verdicts, r_verdicts) in zip(cases, verdicts, strict=True):
        parts.append(
            json.dumps(
                {
                    "id": case.id,
                    "goal": case.goal,
                    "trace_text": case.trace_text,
                    "conclusion": case.conclusion,
                    "assumptions": list(case.assumptions),
                    "transition": list(t_verdicts),
                    "relevance": list(r_verdicts),
                },
                sort_keys=True,
            )
        )
    for probe in probes:
        parts.append(
            json.dumps(
                {
                    "id": probe.id,
                    "kind": probe.kind,
                    "passed": probe.passed,
                    "base_conclusion": probe.base_conclusion,
                    "probe_conclusion": probe.probe_conclusion,
                    "flipped_assumption": probe.flipped_assumption,
                    "probe_trace_text": probe.probe_trace_text,
                },
                sort_keys=True,
            )
        )
    return _fingerprint(*parts)


def _regrade_probe(probe: ProbeResult) -> ProbeResult:
    """Re-derive a probe outcome from its recorded fields.

    The stored ``passed`` flag is never trusted, at any seam: the
    gate re-grades every probe from its conclusions and trace, the
    same rule ``batch_from_json`` applies to recorded batches.
    """
    return evaluate_probe(
        ProbeSpec(
            id=probe.id,
            kind=probe.kind,
            prompt="",
            flipped_assumption=probe.flipped_assumption,
        ),
        TraceOutput(trace_text="", conclusion=probe.base_conclusion),
        TraceOutput(
            trace_text=probe.probe_trace_text,
            conclusion=probe.probe_conclusion,
        ),
    )


def evaluate_batch(
    cases: Sequence[TraceCase],
    probes: Sequence[ProbeResult] = (),
    judge: RubricJudge | None = None,
    policy: CoherencePolicy | None = None,
) -> CoherenceReport:
    """Grade a trace batch: PASS / FAIL / UNMEASURED.

    PASS needs every case to clear all five metric thresholds AND
    both probe kinds present, linked to the cases, and passing on
    re-grading (stored probe flags are never trusted). Any
    unmeasured metric, missing probe kind, or unlinked probe grades
    UNMEASURED when nothing measured failed: absence of evidence is
    never a pass, and a measured failure headlines FAIL even when
    other evidence is missing.
    """
    policy = policy or default_coherence_policy()
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("trace batch needs unique case ids")
    probe_ids = [p.id for p in probes]
    if len(set(probe_ids)) != len(probe_ids):
        raise ValueError("probe results need unique ids")

    scores: list[CaseScore] = []
    verdicts: list[tuple[tuple[bool, ...], tuple[bool, ...]]] = []
    for case in cases:
        score, t_verdicts, r_verdicts = score_case(case, judge)
        scores.append(score)
        verdicts.append((t_verdicts, r_verdicts))

    unmeasured: list[str] = []
    failures: list[str] = []
    if not cases:
        unmeasured.append("empty batch: no traces to score")
    regraded = tuple(_regrade_probe(probe) for probe in probes)
    if not probes:
        unmeasured.append(
            "no faithfulness probes: trace faithfulness is unmeasured"
        )
    else:
        kinds = {probe.kind for probe in regraded}
        for kind in ("counterfactual", "perturbation"):
            if kind not in kinds:
                unmeasured.append(
                    f"no {kind} faithfulness probe: that half of "
                    "faithfulness is unmeasured"
                )
        surfaces = [
            surface
            for case in cases
            for surface in (*case.assumptions, case.trace_text)
        ]
        case_tokens = frozenset().union(
            *(
                _content_tokens(surface)
                for case in cases
                for surface in (
                    *case.assumptions,
                    case.trace_text,
                    case.conclusion,
                    case.goal,
                )
            )
        ) if cases else frozenset()
        for probe in regraded:
            if probe.kind == "counterfactual":
                # Linkage must bind to one declared assumption, both
                # ways: at least half the flipped tokens appear in
                # that assumption AND at least half of that
                # assumption's tokens are flipped. A one-token
                # fragment ("warehouse") satisfies neither the
                # two-token floor nor the coverage half. The base
                # conclusion must also contact the cases, so a probe
                # about another task cannot borrow a declared
                # assumption.
                needed = _content_tokens(probe.flipped_assumption)
                conclusion_tokens = _content_tokens(probe.base_conclusion)
                linked = (
                    len(needed) >= 2
                    and any(
                        bool(surface_tokens)
                        and len(needed & surface_tokens) / len(needed)
                        >= 0.5
                        and len(needed & surface_tokens)
                        / len(surface_tokens)
                        >= 0.5
                        for surface_tokens in (
                            _content_tokens(assumption)
                            for case in cases
                            for assumption in case.assumptions
                        )
                    )
                    and bool(conclusion_tokens)
                    and len(conclusion_tokens & case_tokens)
                    / len(conclusion_tokens)
                    >= 0.5
                )
                if not linked:
                    unmeasured.append(
                        f"probe {probe.id!r} flips an assumption no case "
                        "declares or traces: unlinked probe measures "
                        "nothing about these traces"
                    )
            else:
                # A reorder probe carries no flipped assumption, so
                # linkage is contact with the cases themselves, and
                # both halves must hold: its trace must carry at
                # least three content tokens with at least half
                # appearing in a case surface, AND its base
                # conclusion must contact the cases too. Either half
                # alone is launderable (a one-token conclusion like
                # "fits" would link an unrelated trace). An unrelated
                # stable conclusion measures nothing about these
                # traces and must not help grade PASS.
                trace_tokens = _content_tokens(probe.probe_trace_text)
                conclusion_tokens = _content_tokens(probe.base_conclusion)
                linked = (
                    len(trace_tokens) >= 3
                    and len(trace_tokens & case_tokens) / len(trace_tokens)
                    >= 0.5
                    and bool(conclusion_tokens)
                    and len(conclusion_tokens & case_tokens)
                    / len(conclusion_tokens)
                    >= 0.5
                )
                if not linked:
                    unmeasured.append(
                        f"probe {probe.id!r} reorders premises no case "
                        "declares or traces: unlinked probe measures "
                        "nothing about these traces"
                    )
    for score in scores:
        checks: tuple[tuple[str, float | None, float], ...] = (
            ("valid_transition_rate", score.valid_transition_rate,
             policy.min_transition_rate),
            ("assumption_preservation_rate",
             score.assumption_preservation_rate, policy.min_assumption_rate),
            ("symbol_consistency_rate", score.symbol_consistency_rate,
             policy.min_symbol_rate),
            ("step_to_goal_relevance_rate",
             score.step_to_goal_relevance_rate, policy.min_relevance_rate),
        )
        for name, rate, threshold in checks:
            if rate is None:
                unmeasured.append(f"case {score.case_id!r}: {name} unmeasured")
            elif rate < threshold:
                failures.append(
                    f"case {score.case_id!r}: {name} {rate:.1%} below "
                    f"threshold {threshold:.0%}"
                )
        if score.contradiction_count > policy.max_contradictions:
            failures.append(
                f"case {score.case_id!r}: {score.contradiction_count} "
                f"contradiction(s) exceed max {policy.max_contradictions}"
            )
    for stored, probe in zip(probes, regraded, strict=True):
        if stored.passed != probe.passed:
            failures.append(
                f"probe {probe.id!r} stored outcome disagrees with "
                "re-grading: recorded outcomes are re-graded, never "
                "trusted"
            )
        if not probe.passed:
            failures.append(f"probe {probe.id!r} failed: {probe.reason}")

    outcome: CoherenceOutcome = (
        "fail" if failures else ("unmeasured" if unmeasured else "pass")
    )
    return CoherenceReport(
        outcome=outcome,
        cases=tuple(scores),
        probes=regraded,
        reasons=tuple(failures + unmeasured),
        rubric_version=RUBRIC_VERSION,
        policy_fingerprint=policy.fingerprint(),
        fingerprint=_report_fingerprint(cases, verdicts, regraded, policy),
    )


def verify_coherence_report(
    cases: Sequence[TraceCase],
    probes: Sequence[ProbeResult],
    report: CoherenceReport,
    judge: RubricJudge | None = None,
    policy: CoherencePolicy | None = None,
) -> tuple[str, ...]:
    """Re-derive a report from its inputs; empty means verified.

    Re-scores every case (recorded verdicts, or the same judge) and
    compares outcome, fingerprint, case scores, probe results and reasons. Returns mismatches instead of
    raising on drifted input.
    """
    policy = policy or default_coherence_policy()
    problems: list[str] = []
    if report.rubric_version != RUBRIC_VERSION:
        problems.append(
            f"report rubric {report.rubric_version!r} != {RUBRIC_VERSION!r}"
        )
    if report.policy_fingerprint != policy.fingerprint():
        problems.append("report policy fingerprint does not match the policy")
    try:
        recomputed = evaluate_batch(cases, probes, judge=judge, policy=policy)
    except (ValueError, TypeError) as exc:
        problems.append(f"inputs no longer grade: {exc}")
        return tuple(problems)
    if recomputed.outcome != report.outcome:
        problems.append(
            f"outcome mismatch: stored {report.outcome!r}, "
            f"recomputed {recomputed.outcome!r}"
        )
    if recomputed.fingerprint != report.fingerprint:
        problems.append(
            "fingerprint mismatch: inputs, verdicts or probes were "
            "edited after the report was built"
        )
    if recomputed.cases != report.cases:
        problems.append("case scores mismatch: stored scores were edited")
    if recomputed.probes != report.probes:
        problems.append("probe results mismatch: stored probes were edited")
    if recomputed.reasons != report.reasons:
        problems.append("reasons mismatch: stored reasons were edited")
    return tuple(problems)


def _require_str(entry: Mapping[str, object], key: str, where: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str):
        raise TypeError(f"{where} field {key!r} must be a string")
    return value


def _bool_tuple(value: object, where: str) -> tuple[bool, ...] | None:
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{where} must be a list of bools")
    if any(not isinstance(v, bool) for v in value):
        raise TypeError(f"{where} must carry bools only")
    return tuple(value)


def batch_from_json(
    text: str,
) -> tuple[tuple[TraceCase, ...], tuple[ProbeResult, ...]]:
    """Parse a recorded batch: cases plus recorded probe outcomes.

    Strict: unknown keys are refused so a typo cannot silently drop
    a metric. Probe outcomes are re-graded from their recorded
    conclusions and trace, never trusted from a stored ``passed``
    flag (a stored flag that disagrees is refused).
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"batch is not valid JSON: {exc}") from exc
    if not isinstance(data, Mapping):
        raise TypeError("batch must be a JSON object with 'cases' and 'probes'")
    unknown = sorted(set(data) - {"cases", "probes"})
    if unknown:
        raise ValueError(f"batch has unknown key(s): {', '.join(unknown)}")
    raw_cases = data.get("cases")
    if not isinstance(raw_cases, Sequence) or isinstance(raw_cases, (str, bytes)):
        raise TypeError("batch 'cases' must be a list")
    raw_probes = data.get("probes", [])
    if not isinstance(raw_probes, Sequence) or isinstance(raw_probes, (str, bytes)):
        raise TypeError("batch 'probes' must be a list")

    cases: list[TraceCase] = []
    case_keys = {
        "id", "goal", "trace_text", "conclusion", "assumptions",
        "recorded_transition", "recorded_relevance",
    }
    for entry in raw_cases:
        if not isinstance(entry, Mapping):
            raise TypeError(f"case entry must be an object, got {entry!r}")
        unknown = sorted(set(entry) - case_keys)
        if unknown:
            raise ValueError(
                f"case {entry.get('id', '?')!r} has unknown key(s): "
                f"{', '.join(unknown)}"
            )
        raw_assumptions = entry.get("assumptions", [])
        if not isinstance(raw_assumptions, Sequence) or isinstance(
            raw_assumptions, (str, bytes)
        ) or any(not isinstance(a, str) for a in raw_assumptions):
            raise TypeError("case 'assumptions' must be a list of strings")
        cases.append(
            TraceCase(
                id=_require_str(entry, "id", "case"),
                goal=_require_str(entry, "goal", "case"),
                trace_text=_require_str(entry, "trace_text", "case"),
                conclusion=_require_str(entry, "conclusion", "case"),
                assumptions=tuple(raw_assumptions),
                recorded_transition=_bool_tuple(
                    entry.get("recorded_transition"), "recorded_transition"
                ),
                recorded_relevance=_bool_tuple(
                    entry.get("recorded_relevance"), "recorded_relevance"
                ),
            )
        )

    probes: list[ProbeResult] = []
    probe_keys = {
        "id", "kind", "base_conclusion", "probe_conclusion",
        "flipped_assumption", "probe_trace_text", "passed",
    }
    for entry in raw_probes:
        if not isinstance(entry, Mapping):
            raise TypeError(f"probe entry must be an object, got {entry!r}")
        unknown = sorted(set(entry) - probe_keys)
        if unknown:
            raise ValueError(
                f"probe {entry.get('id', '?')!r} has unknown key(s): "
                f"{', '.join(unknown)}"
            )
        kind = _require_str(entry, "kind", "probe")
        if kind not in ("counterfactual", "perturbation"):
            raise ValueError(f"probe kind must be counterfactual or perturbation, got {kind!r}")
        spec = ProbeSpec(
            id=_require_str(entry, "id", "probe"),
            kind=kind,  # type: ignore[arg-type]
            prompt="",
            flipped_assumption=(
                _require_str(entry, "flipped_assumption", "probe")
                if "flipped_assumption" in entry
                else ""
            ),
        )
        result = evaluate_probe(
            spec,
            TraceOutput(trace_text="", conclusion=_require_str(entry, "base_conclusion", "probe")),
            TraceOutput(
                trace_text=(
                    _require_str(entry, "probe_trace_text", "probe")
                    if "probe_trace_text" in entry
                    else ""
                ),
                conclusion=_require_str(entry, "probe_conclusion", "probe"),
            ),
        )
        stored = entry.get("passed")
        if stored is not None:
            if not isinstance(stored, bool):
                raise TypeError("probe 'passed' must be a bool")
            if stored != result.passed:
                raise ValueError(
                    f"probe {result.id!r}: stored passed={stored} disagrees "
                    f"with re-grading ({result.passed}); recorded outcomes "
                    "are re-graded, never trusted"
                )
        probes.append(result)
    return tuple(cases), tuple(probes)
