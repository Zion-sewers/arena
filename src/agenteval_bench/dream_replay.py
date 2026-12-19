"""Dream-state replay harness: sampled historical answers, drift taxonomy.

Issue #71. Offline, on a declared cadence, a sample of historical agent
answers is recomputed by a fresh agent and diffed against the original.
Every disagreement is classified into a closed drift taxonomy, and a
report with an unclassified diff cannot close. A cause that shows up
across agents is systemic: its fix must be shared across the affected
agents, and a per-agent patch for a systemic cause is rejected.

What is enforced here, not merely described:

- Sampling is systematic and stratified by agent. The caller declares
  sample size, cadence, and seed in a ``DreamPlan``; the selection is a
  deterministic function of the population and the plan. There is no
  API that accepts caller-chosen answer ids, so cherry-picking has no
  surface. Input order does not change the sample.
- The taxonomy is closed (``DreamDriftKind``) and each kind demands its own
  typed evidence (``DreamEvidenceKind``): a world-moved claim needs a
  world-fact change, a prompt-imprecision claim needs an ambiguity
  note, a genuine-regression claim needs the expected behavior.
  A classification without matching evidence cannot be constructed.
- Unclassified diffs, recompute errors, and missing recomputations
  keep the report OPEN. They are named findings, never dropped.
- Systemic causes (same cause key classified across at least
  ``plan.systemic_min_agents`` distinct agents) require a SHARED fix
  covering every affected agent. A PER_AGENT fix naming a systemic
  cause is a blocking finding. Non-systemic regression and
  prompt-imprecision causes require a fix covering the affected
  agent; world-moved causes require evidence, not a fix.
- An empty population is UNMEASURED, never a vacuous close.

Protocol only: recomputations are recorded inputs (or a caller-supplied
``recompute`` callable through ``run_dream_replay_live``). This module
ships no live agent transport and makes no claim that a recorded
recomputation came from a fresh agent; provenance of the recomputation
is the caller's attestation, recorded in the case file.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum
from types import MappingProxyType


class DreamDriftKind(str, Enum):
    """Closed disagreement taxonomy (issue #71)."""

    WORLD_MOVED = "world_moved"
    PROMPT_IMPRECISION = "prompt_imprecision"
    GENUINE_REGRESSION = "genuine_regression"


class DreamEvidenceKind(str, Enum):
    """Typed evidence a classification must carry, one kind per drift."""

    WORLD_FACT_CHANGE = "world_fact_change"
    AMBIGUITY_NOTE = "ambiguity_note"
    EXPECTED_BEHAVIOR = "expected_behavior"


REQUIRED_EVIDENCE: Mapping[DreamDriftKind, DreamEvidenceKind] = MappingProxyType(
    {
        DreamDriftKind.WORLD_MOVED: DreamEvidenceKind.WORLD_FACT_CHANGE,
        DreamDriftKind.PROMPT_IMPRECISION: DreamEvidenceKind.AMBIGUITY_NOTE,
        DreamDriftKind.GENUINE_REGRESSION: DreamEvidenceKind.EXPECTED_BEHAVIOR,
    }
)

# Kinds whose cause must land a fix before the report can close.
# WORLD_MOVED is exempt: the original answer was right for its world;
# the evidence, not a patch, is the deliverable.
FIX_REQUIRED_KINDS: frozenset[DreamDriftKind] = frozenset(
    {DreamDriftKind.PROMPT_IMPRECISION, DreamDriftKind.GENUINE_REGRESSION}
)


class DreamFixScope(str, Enum):
    SHARED = "shared"
    PER_AGENT = "per_agent"


class DreamVerdict(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    UNMEASURED = "unmeasured"


def _non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a positive int, got {value!r}")
    return value


@dataclass(frozen=True)
class DreamHistoricalAnswer:
    """One recorded historical answer in the replay population."""

    answer_id: str
    agent_id: str
    prompt: str
    original_answer: str
    recorded_at: str  # ISO date or datetime; ordering key, parsed at load

    def __post_init__(self) -> None:
        _non_empty(self.answer_id, "answer_id")
        _non_empty(self.agent_id, "agent_id")
        _non_empty(self.prompt, "prompt")
        _non_empty(self.original_answer, "original_answer")
        _non_empty(self.recorded_at, "recorded_at")
        try:
            date.fromisoformat(self.recorded_at[:10])
        except ValueError:
            raise ValueError(
                f"recorded_at must start with an ISO date, got {self.recorded_at!r}"
            ) from None


@dataclass(frozen=True)
class DreamPlan:
    """Declared sampling contract: size, cadence, seed, systemic bar."""

    sample_size: int
    cadence_days: int
    seed: int
    systemic_min_agents: int = 2

    def __post_init__(self) -> None:
        _positive_int(self.sample_size, "sample_size")
        _positive_int(self.cadence_days, "cadence_days")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be an int, got {self.seed!r}")
        _positive_int(self.systemic_min_agents, "systemic_min_agents")
        if self.systemic_min_agents < 2:
            raise ValueError(
                "systemic_min_agents must be at least 2: one agent cannot "
                "prove a cause is systemic"
            )


@dataclass(frozen=True)
class DreamRecomputation:
    """A fresh agent's recomputed answer, or the error it produced."""

    answer_id: str
    recomputed_answer: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        _non_empty(self.answer_id, "answer_id")
        if (self.recomputed_answer is None) == (self.error is None):
            raise ValueError(
                "exactly one of recomputed_answer and error must be set"
            )
        if self.recomputed_answer is not None:
            _non_empty(self.recomputed_answer, "recomputed_answer")
        if self.error is not None:
            _non_empty(self.error, "error")


@dataclass(frozen=True)
class DreamClassification:
    """One diff's taxonomy verdict, with its typed evidence."""

    answer_id: str
    kind: DreamDriftKind
    cause_key: str
    evidence_kind: DreamEvidenceKind
    evidence: str

    def __post_init__(self) -> None:
        _non_empty(self.answer_id, "answer_id")
        _non_empty(self.cause_key, "cause_key")
        _non_empty(self.evidence, "evidence")
        if not isinstance(self.kind, DreamDriftKind):
            raise TypeError(f"kind must be a DreamDriftKind, got {self.kind!r}")
        required = REQUIRED_EVIDENCE[self.kind]
        if self.evidence_kind is not required:
            raise ValueError(
                f"{self.kind.value} requires {required.value} evidence, "
                f"got {self.evidence_kind!r}"
            )


@dataclass(frozen=True)
class DreamFixProposal:
    """A fix for one cause key, shared or per-agent.

    ``reference`` names the artifact the fix lands as (a PR or issue
    reference). A summary alone cannot close a report: the reference
    is what a reader checks. This module cannot verify the artifact
    merged; it refuses a fix record that names nothing checkable.
    """

    fix_id: str
    cause_key: str
    scope: DreamFixScope
    target_agents: tuple[str, ...]
    summary: str
    reference: str

    def __post_init__(self) -> None:
        _non_empty(self.fix_id, "fix_id")
        _non_empty(self.cause_key, "cause_key")
        _non_empty(self.summary, "summary")
        _non_empty(self.reference, "reference")
        if not isinstance(self.scope, DreamFixScope):
            raise TypeError(f"scope must be a DreamFixScope, got {self.scope!r}")
        targets = tuple(self.target_agents)
        object.__setattr__(self, "target_agents", targets)
        for target in targets:
            _non_empty(target, "target_agents entry")
        if len(set(targets)) != len(targets):
            raise ValueError(f"fix {self.fix_id}: duplicate target agents")
        if self.scope is DreamFixScope.PER_AGENT and len(targets) != 1:
            raise ValueError(
                f"fix {self.fix_id}: a per-agent fix targets exactly one agent"
            )
        if self.scope is DreamFixScope.SHARED and len(targets) < 2:
            raise ValueError(
                f"fix {self.fix_id}: a shared fix targets at least two agents"
            )


@dataclass(frozen=True)
class DreamDiff:
    answer_id: str
    agent_id: str
    agreed: bool
    classification: DreamClassification | None = None
    recompute_error: str | None = None


@dataclass(frozen=True)
class DreamReport:
    verdict: DreamVerdict
    population_size: int
    sampled_ids: tuple[str, ...]
    census: bool
    diffs: tuple[DreamDiff, ...]
    findings: tuple[str, ...]
    systemic_causes: tuple[str, ...]

    @property
    def sampled(self) -> int:
        return len(self.sampled_ids)

    @property
    def recompute_failures(self) -> int:
        """Sampled answers with no usable recomputation (missing/error)."""
        return sum(1 for d in self.diffs if d.recompute_error is not None)

    @property
    def disagreements(self) -> int:
        """Recomputed answers that differ from the original.

        Recompute failures are not disagreements: counting them would
        conflate agent drift with a broken recompute pipeline.
        """
        return sum(
            1
            for d in self.diffs
            if not d.agreed and d.recompute_error is None
        )

    @property
    def disagreement_rate(self) -> float | None:
        """Diffs per successfully recomputed answer.

        None when nothing was successfully recomputed, so a fully
        broken pipeline reports no rate instead of a fake 1.0.
        """
        recomputed = len(self.sampled_ids) - self.recompute_failures
        if recomputed <= 0:
            return None
        return self.disagreements / recomputed

    @property
    def unclassified_ids(self) -> tuple[str, ...]:
        return tuple(
            d.answer_id
            for d in self.diffs
            if not d.agreed and d.classification is None
        )

    def count_by_kind(self, kind: DreamDriftKind) -> int:
        return sum(
            1
            for d in self.diffs
            if d.classification is not None and d.classification.kind is kind
        )


@dataclass(frozen=True)
class DreamAudit:
    ok: bool
    findings: tuple[str, ...]


@dataclass(frozen=True)
class DreamCase:
    plan: DreamPlan
    population: tuple[DreamHistoricalAnswer, ...]
    recomputations: tuple[DreamRecomputation, ...]
    classifications: tuple[DreamClassification, ...]
    fixes: tuple[DreamFixProposal, ...]


def _allocation(strata_sizes: Mapping[str, int], sample_size: int) -> dict[str, int]:
    """Per-agent allocation: one seat each, rest proportional.

    Largest-remainder on the remaining seats, ties broken by agent id,
    capped at stratum size with redistribution. Deterministic.
    """
    agents = sorted(strata_sizes)
    alloc = {agent: 1 for agent in agents}
    remaining = sample_size - len(agents)
    while remaining > 0:
        open_agents = [a for a in agents if alloc[a] < strata_sizes[a]]
        if not open_agents:
            break
        total_open = sum(strata_sizes[a] for a in open_agents)
        quotas = {
            a: remaining * strata_sizes[a] / total_open for a in open_agents
        }
        granted = 0
        for agent in open_agents:
            give = min(int(quotas[agent]), strata_sizes[agent] - alloc[agent])
            alloc[agent] += give
            granted += give
        remaining -= granted
        if remaining == 0:
            break
        # Largest fractional remainder first, agent id breaks ties.
        by_remainder = sorted(
            (a for a in open_agents if alloc[a] < strata_sizes[a]),
            key=lambda a: (-(quotas[a] - int(quotas[a])), a),
        )
        if not by_remainder:
            break
        for agent in by_remainder:
            if remaining == 0:
                break
            alloc[agent] += 1
            remaining -= 1
    return alloc


def systematic_sample(
    population: Sequence[DreamHistoricalAnswer], plan: DreamPlan
) -> tuple[DreamHistoricalAnswer, ...]:
    """Stratified systematic sample; a function of population and plan only.

    Within each agent stratum, records sort by (recorded_at, answer_id)
    and every k-th record is taken from a seeded start offset, so the
    draw covers the stratum's whole time range instead of clustering.
    A sample at least as large as the population is a census.
    """
    _check_population(population)
    if not population:
        return ()
    if plan.sample_size >= len(population):
        return tuple(sorted(population, key=lambda r: (r.recorded_at, r.answer_id)))
    strata: dict[str, list[DreamHistoricalAnswer]] = {}
    for record in population:
        strata.setdefault(record.agent_id, []).append(record)
    if plan.sample_size < len(strata):
        raise ValueError(
            f"sample_size {plan.sample_size} cannot represent "
            f"{len(strata)} agents; every agent stratum gets a seat or "
            "the plan is refused"
        )
    alloc = _allocation(
        {agent: len(rows) for agent, rows in strata.items()}, plan.sample_size
    )
    sampled: list[DreamHistoricalAnswer] = []
    for agent in sorted(strata):
        rows = sorted(strata[agent], key=lambda r: (r.recorded_at, r.answer_id))
        take = alloc[agent]
        interval = len(rows) / take
        digest = hashlib.sha256(f"{plan.seed}:{agent}".encode()).digest()
        start = int.from_bytes(digest[:8], "big") / 2**64 * interval
        indices = {int(start + i * interval) for i in range(take)}
        # interval >= 1 keeps indices distinct; the guard makes a
        # short draw loud instead of silently undersampling.
        if len(indices) != take:
            raise ValueError(f"systematic draw for {agent} collapsed")
        sampled.extend(rows[i] for i in sorted(indices))
    return tuple(sorted(sampled, key=lambda r: (r.recorded_at, r.answer_id)))


def _check_population(population: Sequence[DreamHistoricalAnswer]) -> None:
    seen: set[str] = set()
    for record in population:
        if record.answer_id in seen:
            raise ValueError(f"duplicate answer_id in population: {record.answer_id}")
        seen.add(record.answer_id)


def _normalize(answer: str) -> str:
    return " ".join(answer.split())


def run_dream_replay(
    population: Sequence[DreamHistoricalAnswer],
    plan: DreamPlan,
    recomputations: Sequence[DreamRecomputation],
    classifications: Sequence[DreamClassification] = (),
    fixes: Sequence[DreamFixProposal] = (),
) -> DreamReport:
    """Diff the systematic sample against recorded recomputations.

    Input-shape errors (recomputation or classification for an
    unsampled answer, duplicates, a fix for an unknown cause) raise
    ValueError. Closure blockers (unclassified diff, recompute error,
    systemic cause without a covering shared fix, per-agent patch for
    a systemic cause, fix-required cause with no covering fix) are
    findings that keep the verdict OPEN.
    """
    sampled = systematic_sample(population, plan)
    sampled_ids = tuple(r.answer_id for r in sampled)
    census = bool(population) and plan.sample_size >= len(population)
    if not population:
        if recomputations or classifications or fixes:
            raise ValueError("empty population takes no recomputations or fixes")
        return DreamReport(
            verdict=DreamVerdict.UNMEASURED,
            population_size=0,
            sampled_ids=(),
            census=False,
            diffs=(),
            findings=("empty population: nothing sampled, nothing measured",),
            systemic_causes=(),
        )

    by_id = {r.answer_id: r for r in sampled}
    recomp: dict[str, DreamRecomputation] = {}
    for item in recomputations:
        if item.answer_id not in by_id:
            raise ValueError(
                f"recomputation for unsampled answer {item.answer_id}: "
                "the sample is systematic, extra recomputations are refused"
            )
        if item.answer_id in recomp:
            raise ValueError(f"duplicate recomputation for {item.answer_id}")
        recomp[item.answer_id] = item

    classified: dict[str, DreamClassification] = {}
    for entry in classifications:
        if entry.answer_id not in by_id:
            raise ValueError(
                f"classification for unsampled answer {entry.answer_id}"
            )
        if entry.answer_id in classified:
            raise ValueError(f"duplicate classification for {entry.answer_id}")
        classified[entry.answer_id] = entry

    diffs: list[DreamDiff] = []
    findings: list[str] = []
    for record in sampled:
        recomp_item = recomp.get(record.answer_id)
        if recomp_item is None:
            diffs.append(
                DreamDiff(
                    answer_id=record.answer_id,
                    agent_id=record.agent_id,
                    agreed=False,
                    recompute_error="missing recomputation",
                )
            )
            findings.append(
                f"{record.answer_id}: missing recomputation, diff unclassified"
            )
            continue
        if recomp_item.error is not None:
            diffs.append(
                DreamDiff(
                    answer_id=record.answer_id,
                    agent_id=record.agent_id,
                    agreed=False,
                    recompute_error=recomp_item.error,
                )
            )
            findings.append(
                f"{record.answer_id}: recompute error ({recomp_item.error}), "
                "diff unclassified"
            )
            continue
        assert recomp_item.recomputed_answer is not None
        agreed = _normalize(recomp_item.recomputed_answer) == _normalize(
            record.original_answer
        )
        classification = classified.get(record.answer_id)
        if agreed and classification is not None:
            raise ValueError(
                f"classification for agreeing answer {record.answer_id}: "
                "only disagreements enter the taxonomy"
            )
        diffs.append(
            DreamDiff(
                answer_id=record.answer_id,
                agent_id=record.agent_id,
                agreed=agreed,
                classification=classification,
            )
        )
        if not agreed and classification is None:
            findings.append(
                f"{record.answer_id}: unclassified diff cannot close"
            )

    # Cause ledger: which agents each classified cause touches, and
    # whether any of its diffs demand a fix.
    cause_agents: dict[str, set[str]] = {}
    cause_needs_fix: dict[str, bool] = {}
    for diff in diffs:
        if diff.classification is None:
            continue
        cause = diff.classification.cause_key
        cause_agents.setdefault(cause, set()).add(diff.agent_id)
        cause_needs_fix[cause] = cause_needs_fix.get(cause, False) or (
            diff.classification.kind in FIX_REQUIRED_KINDS
        )
    systemic = tuple(
        sorted(
            cause
            for cause, agents in cause_agents.items()
            if len(agents) >= plan.systemic_min_agents
        )
    )

    fix_ids: set[str] = set()
    fixes_by_cause: dict[str, list[DreamFixProposal]] = {}
    for fix in fixes:
        if fix.fix_id in fix_ids:
            raise ValueError(f"duplicate fix_id: {fix.fix_id}")
        fix_ids.add(fix.fix_id)
        if fix.cause_key not in cause_agents:
            raise ValueError(
                f"fix {fix.fix_id} names unknown cause {fix.cause_key}: "
                "fixes attach to classified causes only"
            )
        fixes_by_cause.setdefault(fix.cause_key, []).append(fix)

    for cause in sorted(cause_agents):
        affected = cause_agents[cause]
        cause_fixes = fixes_by_cause.get(cause, [])
        if cause in systemic:
            for fix in cause_fixes:
                if fix.scope is DreamFixScope.PER_AGENT:
                    findings.append(
                        f"cause {cause} is systemic across "
                        f"{sorted(affected)}: per-agent fix {fix.fix_id} "
                        "rejected, systemic causes land as shared fixes"
                    )
            covering = [
                fix
                for fix in cause_fixes
                if fix.scope is DreamFixScope.SHARED
                and affected <= set(fix.target_agents)
            ]
            if cause_needs_fix[cause] and not covering:
                findings.append(
                    f"cause {cause} is systemic across {sorted(affected)} "
                    "with no shared fix covering every affected agent"
                )
        elif cause_needs_fix[cause]:
            covering = [
                fix
                for fix in cause_fixes
                if affected <= set(fix.target_agents)
            ]
            if not covering:
                findings.append(
                    f"cause {cause} affects {sorted(affected)} with no "
                    "fix covering the affected agent"
                )

    return DreamReport(
        verdict=DreamVerdict.OPEN if findings else DreamVerdict.CLOSED,
        population_size=len(population),
        sampled_ids=sampled_ids,
        census=census,
        diffs=tuple(diffs),
        findings=tuple(findings),
        systemic_causes=systemic,
    )


def run_dream_replay_live(
    population: Sequence[DreamHistoricalAnswer],
    plan: DreamPlan,
    recompute: Callable[[DreamHistoricalAnswer], str],
    classifications: Sequence[DreamClassification] = (),
    fixes: Sequence[DreamFixProposal] = (),
) -> DreamReport:
    """Sample, recompute each sampled answer with a fresh agent, diff.

    A recompute exception becomes a named recompute error on that diff
    (exception type only); it never crashes the run and never drops
    the sampled answer from the report.
    """
    sampled = systematic_sample(population, plan)
    recomputations: list[DreamRecomputation] = []
    for record in sampled:
        try:
            answer = recompute(record)
        except Exception as exc:  # noqa: BLE001 - recompute failure is a named finding, never dropped
            recomputations.append(
                DreamRecomputation(
                    answer_id=record.answer_id,
                    error=f"{type(exc).__name__} during recompute",
                )
            )
        else:
            if not isinstance(answer, str) or not answer.strip():
                recomputations.append(
                    DreamRecomputation(
                        answer_id=record.answer_id,
                        error="empty or non-string recomputed answer",
                    )
                )
            else:
                recomputations.append(
                    DreamRecomputation(
                        answer_id=record.answer_id, recomputed_answer=answer
                    )
                )
    return run_dream_replay(
        population, plan, recomputations, classifications, fixes
    )


def audit_dream(
    population: Sequence[DreamHistoricalAnswer],
    plan: DreamPlan,
    report: DreamReport,
) -> DreamAudit:
    """Recount: the report's sample must be the systematic selection."""
    findings: list[str] = []
    expected = tuple(r.answer_id for r in systematic_sample(population, plan))
    if report.sampled_ids != expected:
        findings.append(
            "sampled_ids do not match the systematic selection for the "
            "declared plan: the sample was not drawn as declared"
        )
    if report.population_size != len(population):
        findings.append("population_size does not recount")
    if tuple(d.answer_id for d in report.diffs) != report.sampled_ids:
        findings.append("diffs do not cover exactly the sampled answers")
    if report.verdict is DreamVerdict.CLOSED and report.findings:
        findings.append("CLOSED verdict carries findings")
    if report.verdict is DreamVerdict.CLOSED and report.unclassified_ids:
        findings.append("CLOSED verdict carries unclassified diffs")
    return DreamAudit(ok=not findings, findings=tuple(findings))


def next_due(last_run: date, plan: DreamPlan) -> date:
    """Next dream-state date under the declared cadence."""
    return last_run + timedelta(days=plan.cadence_days)


def is_due(today: date, last_run: date | None, plan: DreamPlan) -> bool:
    """True when the cadence says a dream run is owed."""
    if last_run is None:
        return True
    return today >= next_due(last_run, plan)


def _exact_keys(obj: Mapping[str, object], keys: set[str], where: str) -> None:
    if set(obj) != keys:
        raise ValueError(
            f"{where}: keys must be exactly {sorted(keys)}, got {sorted(obj)}"
        )


def _as_obj(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{where} must be a JSON object")
    return value


def _as_list(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{where} must be a JSON list")
    return value


def _as_str(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{where} must be a string")
    return value


def _as_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where} must be an int")
    return value


def dream_case_from_json(text: str) -> DreamCase:
    """Strict case-file parse: exact keys, typed values, no coercion."""
    raw = _as_obj(json.loads(text), "case")
    _exact_keys(
        raw,
        {"plan", "population", "recomputations", "classifications", "fixes"},
        "case",
    )
    plan_raw = _as_obj(raw["plan"], "plan")
    _exact_keys(
        plan_raw,
        {"sample_size", "cadence_days", "seed", "systemic_min_agents"},
        "plan",
    )
    plan = DreamPlan(
        sample_size=_as_int(plan_raw["sample_size"], "plan.sample_size"),
        cadence_days=_as_int(plan_raw["cadence_days"], "plan.cadence_days"),
        seed=_as_int(plan_raw["seed"], "plan.seed"),
        systemic_min_agents=_as_int(
            plan_raw["systemic_min_agents"], "plan.systemic_min_agents"
        ),
    )
    population: list[DreamHistoricalAnswer] = []
    for i, entry in enumerate(_as_list(raw["population"], "population")):
        obj = _as_obj(entry, f"population[{i}]")
        _exact_keys(
            obj,
            {"answer_id", "agent_id", "prompt", "original_answer", "recorded_at"},
            f"population[{i}]",
        )
        population.append(
            DreamHistoricalAnswer(
                answer_id=_as_str(obj["answer_id"], f"population[{i}].answer_id"),
                agent_id=_as_str(obj["agent_id"], f"population[{i}].agent_id"),
                prompt=_as_str(obj["prompt"], f"population[{i}].prompt"),
                original_answer=_as_str(
                    obj["original_answer"], f"population[{i}].original_answer"
                ),
                recorded_at=_as_str(
                    obj["recorded_at"], f"population[{i}].recorded_at"
                ),
            )
        )
    recomputations: list[DreamRecomputation] = []
    for i, entry in enumerate(_as_list(raw["recomputations"], "recomputations")):
        obj = _as_obj(entry, f"recomputations[{i}]")
        _exact_keys(
            obj,
            {"answer_id", "recomputed_answer", "error"},
            f"recomputations[{i}]",
        )
        answer = obj["recomputed_answer"]
        error = obj["error"]
        recomputations.append(
            DreamRecomputation(
                answer_id=_as_str(obj["answer_id"], f"recomputations[{i}].answer_id"),
                recomputed_answer=(
                    None
                    if answer is None
                    else _as_str(answer, f"recomputations[{i}].recomputed_answer")
                ),
                error=(
                    None
                    if error is None
                    else _as_str(error, f"recomputations[{i}].error")
                ),
            )
        )
    classifications: list[DreamClassification] = []
    for i, entry in enumerate(_as_list(raw["classifications"], "classifications")):
        obj = _as_obj(entry, f"classifications[{i}]")
        _exact_keys(
            obj,
            {"answer_id", "kind", "cause_key", "evidence_kind", "evidence"},
            f"classifications[{i}]",
        )
        try:
            kind = DreamDriftKind(_as_str(obj["kind"], f"classifications[{i}].kind"))
            evidence_kind = DreamEvidenceKind(
                _as_str(obj["evidence_kind"], f"classifications[{i}].evidence_kind")
            )
        except ValueError:
            raise ValueError(
                f"classifications[{i}]: kind and evidence_kind must be "
                "taxonomy values"
            ) from None
        classifications.append(
            DreamClassification(
                answer_id=_as_str(
                    obj["answer_id"], f"classifications[{i}].answer_id"
                ),
                kind=kind,
                cause_key=_as_str(obj["cause_key"], f"classifications[{i}].cause_key"),
                evidence_kind=evidence_kind,
                evidence=_as_str(obj["evidence"], f"classifications[{i}].evidence"),
            )
        )
    fixes: list[DreamFixProposal] = []
    for i, entry in enumerate(_as_list(raw["fixes"], "fixes")):
        obj = _as_obj(entry, f"fixes[{i}]")
        _exact_keys(
            obj,
            {"fix_id", "cause_key", "scope", "target_agents", "summary", "reference"},
            f"fixes[{i}]",
        )
        try:
            scope = DreamFixScope(_as_str(obj["scope"], f"fixes[{i}].scope"))
        except ValueError:
            raise ValueError(f"fixes[{i}]: scope must be shared or per_agent") from None
        fixes.append(
            DreamFixProposal(
                fix_id=_as_str(obj["fix_id"], f"fixes[{i}].fix_id"),
                cause_key=_as_str(obj["cause_key"], f"fixes[{i}].cause_key"),
                scope=scope,
                target_agents=tuple(
                    _as_str(t, f"fixes[{i}].target_agents entry")
                    for t in _as_list(
                        obj["target_agents"], f"fixes[{i}].target_agents"
                    )
                ),
                summary=_as_str(obj["summary"], f"fixes[{i}].summary"),
                reference=_as_str(obj["reference"], f"fixes[{i}].reference"),
            )
        )
    return DreamCase(
        plan=plan,
        population=tuple(population),
        recomputations=tuple(recomputations),
        classifications=tuple(classifications),
        fixes=tuple(fixes),
    )


def run_dream_case(case: DreamCase) -> DreamReport:
    return run_dream_replay(
        case.population,
        case.plan,
        case.recomputations,
        case.classifications,
        case.fixes,
    )
