"""Dream-state replay harness enforcement (arena#71).

Every acceptance criterion is pinned by a test that would fail if the
rule were prose: systematic stratified sampling (order-invariant, no
caller-chosen ids), closed taxonomy with typed evidence, unclassified
diffs cannot close, systemic causes reject per-agent patches.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from agenteval_bench.dream_replay import (
    DreamClassification,
    DreamDriftKind,
    DreamEvidenceKind,
    DreamFixProposal,
    DreamFixScope,
    DreamHistoricalAnswer,
    DreamPlan,
    DreamRecomputation,
    DreamVerdict,
    audit_dream,
    dream_case_from_json,
    dream_is_due,
    dream_next_due,
    run_dream_case,
    run_dream_replay,
    run_dream_replay_live,
    systematic_dream_sample,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "dream-replay.json"
RUN_DATE = "2026-12-19"


def _pop(agents: tuple[str, ...] = ("alpha", "beta", "gamma"), per: int = 4):
    return tuple(
        DreamHistoricalAnswer(
            answer_id=f"{agent}-{i}",
            agent_id=agent,
            prompt=f"prompt {agent} {i}",
            original_answer=f"answer {agent} {i}",
            recorded_at=f"2026-11-{i:02d}",
        )
        for agent in agents
        for i in range(1, per + 1)
    )


def _plan(**overrides: object) -> DreamPlan:
    fields: dict[str, object] = {
        "sample_size": 6,
        "cadence_days": 7,
        "seed": 71,
        "causes": ("cause-a", "shared-cause", "fact-change"),
    }
    fields.update(overrides)
    return DreamPlan(**fields)  # type: ignore[arg-type]


def _agreeing(population, plan) -> list[DreamRecomputation]:
    return [
        DreamRecomputation(answer_id=r.answer_id, recomputed_answer=r.original_answer)
        for r in systematic_dream_sample(population, plan)
    ]


def _regression(answer_id: str, cause: str = "cause-a") -> DreamClassification:
    return DreamClassification(
        answer_id=answer_id,
        kind=DreamDriftKind.GENUINE_REGRESSION,
        cause_key=cause,
        evidence_kind=DreamEvidenceKind.EXPECTED_BEHAVIOR,
        evidence="expected behavior on record",
    )


# --- sampling -------------------------------------------------------


def test_sample_is_systematic_stratified_and_order_invariant() -> None:
    pop = _pop()
    plan = _plan()
    forward = [r.answer_id for r in systematic_dream_sample(pop, plan)]
    reversed_input = [r.answer_id for r in systematic_dream_sample(pop[::-1], plan)]
    assert forward == reversed_input
    assert len(forward) == plan.sample_size
    sampled_agents = {r.agent_id for r in systematic_dream_sample(pop, plan)}
    assert sampled_agents == {"alpha", "beta", "gamma"}


def test_sample_size_below_agent_count_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot represent"):
        systematic_dream_sample(_pop(), _plan(sample_size=2))


def test_census_when_sample_covers_population() -> None:
    pop = _pop(per=2)
    plan = _plan(sample_size=99)
    report = run_dream_replay(pop, plan, _agreeing(pop, plan), run_date=RUN_DATE)
    assert report.census is True
    assert report.sampled == len(pop)
    assert report.verdict is DreamVerdict.CLOSED


def test_duplicate_answer_ids_refused() -> None:
    pop = _pop(per=1)
    with pytest.raises(ValueError, match="duplicate answer_id"):
        systematic_dream_sample(pop + pop[:1], _plan(sample_size=3))


def test_plan_declares_size_cadence_and_systemic_bar() -> None:
    for bad in (
        {"sample_size": 0},
        {"sample_size": True},
        {"cadence_days": 0},
        {"seed": "71"},
        {"systemic_min_agents": 1},
    ):
        with pytest.raises((ValueError, TypeError)):
            _plan(**bad)
    plan = _plan()
    assert dream_next_due(date(2026, 12, 12), plan) == date(2026, 12, 19)
    assert dream_is_due(date(2026, 12, 19), date(2026, 12, 12), plan)
    assert not dream_is_due(date(2026, 12, 18), date(2026, 12, 12), plan)
    assert dream_is_due(date(2026, 12, 18), None, plan)


def test_uneven_strata_still_seat_every_agent() -> None:
    pop = _pop(agents=("big",), per=20) + _pop(agents=("small",), per=1)
    sampled = systematic_dream_sample(pop, _plan(sample_size=5))
    assert {r.agent_id for r in sampled} == {"big", "small"}
    assert len(sampled) == 5


# --- taxonomy and closure -------------------------------------------


def test_unclassified_diff_cannot_close() -> None:
    pop, plan = _pop(), _plan()
    recomps = _agreeing(pop, plan)
    recomps[0] = DreamRecomputation(
        answer_id=recomps[0].answer_id, recomputed_answer="something else"
    )
    report = run_dream_replay(pop, plan, recomps, run_date=RUN_DATE)
    assert report.verdict is DreamVerdict.OPEN
    assert report.unclassified_ids == (recomps[0].answer_id,)
    assert any("unclassified" in f for f in report.findings)


def test_classification_requires_matching_typed_evidence() -> None:
    with pytest.raises(ValueError, match="requires world_fact_change"):
        DreamClassification(
            answer_id="a-1",
            kind=DreamDriftKind.WORLD_MOVED,
            cause_key="c",
            evidence_kind=DreamEvidenceKind.AMBIGUITY_NOTE,
            evidence="note",
        )
    with pytest.raises(ValueError, match="non-empty"):
        DreamClassification(
            answer_id="a-1",
            kind=DreamDriftKind.GENUINE_REGRESSION,
            cause_key="c",
            evidence_kind=DreamEvidenceKind.EXPECTED_BEHAVIOR,
            evidence="  ",
        )


def test_world_moved_needs_evidence_not_a_fix() -> None:
    pop, plan = _pop(), _plan()
    recomps = _agreeing(pop, plan)
    target = recomps[0].answer_id
    recomps[0] = DreamRecomputation(answer_id=target, recomputed_answer="new world")
    report = run_dream_replay(
        pop,
        plan,
        recomps,
        classifications=[
            DreamClassification(
                answer_id=target,
                kind=DreamDriftKind.WORLD_MOVED,
                cause_key="fact-change",
                evidence_kind=DreamEvidenceKind.WORLD_FACT_CHANGE,
                evidence="fact revised after recording",
            )
        ],
        run_date=RUN_DATE,
    )
    assert report.verdict is DreamVerdict.CLOSED
    assert report.count_by_kind(DreamDriftKind.WORLD_MOVED) == 1


def test_regression_without_fix_stays_open() -> None:
    pop, plan = _pop(), _plan()
    recomps = _agreeing(pop, plan)
    target = recomps[0]
    recomps[0] = DreamRecomputation(
        answer_id=target.answer_id, recomputed_answer="degraded"
    )
    report = run_dream_replay(
        pop, plan, recomps,
        classifications=[_regression(target.answer_id)],
        run_date=RUN_DATE,
    )
    assert report.verdict is DreamVerdict.OPEN
    assert any("no fix covering" in f for f in report.findings)


def test_missing_and_error_recomputations_block_closure() -> None:
    pop, plan = _pop(), _plan()
    recomps = _agreeing(pop, plan)
    missing = recomps.pop()
    recomps[0] = DreamRecomputation(
        answer_id=recomps[0].answer_id, error="TimeoutError during recompute"
    )
    report = run_dream_replay(pop, plan, recomps, run_date=RUN_DATE)
    assert report.verdict is DreamVerdict.OPEN
    assert missing.answer_id in report.unclassified_ids
    assert recomps[0].answer_id in report.unclassified_ids
    assert report.sampled == plan.sample_size  # nothing dropped


def test_live_recompute_exception_is_recorded_not_dropped() -> None:
    pop, plan = _pop(), _plan()
    sampled = systematic_dream_sample(pop, plan)
    failing = sampled[0].answer_id

    originals = {r.answer_id: r.original_answer for r in sampled}

    def recompute(record) -> str:
        if record.answer_id == failing:
            raise RuntimeError("secret detail must not leak")
        return originals[record.answer_id]

    report = run_dream_replay_live(pop, plan, recompute, run_date=RUN_DATE)
    assert report.verdict is DreamVerdict.OPEN
    diff = next(d for d in report.diffs if d.answer_id == failing)
    assert diff.recompute_error == "RuntimeError during recompute"
    assert "secret" not in " ".join(report.findings)


def test_empty_population_is_unmeasured_never_closed() -> None:
    report = run_dream_replay((), _plan(), (), run_date=RUN_DATE)
    assert report.verdict is DreamVerdict.UNMEASURED
    assert report.disagreement_rate is None


def test_whitespace_only_difference_agrees() -> None:
    pop, plan = _pop(per=1), _plan(sample_size=3)
    recomps = [
        DreamRecomputation(
            answer_id=r.answer_id,
            recomputed_answer="  " + r.original_answer.replace(" ", "   ") + "\n",
        )
        for r in systematic_dream_sample(pop, plan)
    ]
    report = run_dream_replay(pop, plan, recomps, run_date=RUN_DATE)
    assert report.verdict is DreamVerdict.CLOSED
    assert report.disagreements == 0


# --- systemic fixes ---------------------------------------------------


def _systemic_case(fixes: list[DreamFixProposal]):
    pop, plan = _pop(), _plan()
    sampled = systematic_dream_sample(pop, plan)
    by_agent: dict[str, DreamHistoricalAnswer] = {}
    for record in sampled:
        by_agent.setdefault(record.agent_id, record)
    targets = [by_agent["alpha"], by_agent["gamma"]]
    recomps = _agreeing(pop, plan)
    recomps = [
        DreamRecomputation(answer_id=r.answer_id, recomputed_answer="degraded")
        if r.answer_id in {t.answer_id for t in targets}
        else r
        for r in recomps
    ]
    classifications = [_regression(t.answer_id, "shared-cause") for t in targets]
    return run_dream_replay(pop, plan, recomps, classifications, fixes, run_date=RUN_DATE)


def test_systemic_cause_rejects_per_agent_patch() -> None:
    report = _systemic_case(
        [
            DreamFixProposal(
                fix_id="fix-alpha",
                cause_key="shared-cause",
                scope=DreamFixScope.PER_AGENT,
                target_agents=("alpha",),
                summary="patch alpha only",
                reference="PR #1",
            ),
            DreamFixProposal(
                fix_id="fix-gamma",
                cause_key="shared-cause",
                scope=DreamFixScope.PER_AGENT,
                target_agents=("gamma",),
                summary="patch gamma only",
                reference="PR #2",
            ),
        ]
    )
    assert report.systemic_causes == ("shared-cause",)
    assert report.verdict is DreamVerdict.OPEN
    assert sum("rejected" in f for f in report.findings) == 2


def test_systemic_cause_closes_with_covering_shared_fix() -> None:
    report = _systemic_case(
        [
            DreamFixProposal(
                fix_id="fix-shared",
                cause_key="shared-cause",
                scope=DreamFixScope.SHARED,
                target_agents=("alpha", "beta", "gamma"),
                summary="fix once in the shared pack",
                reference="PR #3",
            )
        ]
    )
    assert report.verdict is DreamVerdict.CLOSED


def test_shared_fix_missing_an_affected_agent_stays_open() -> None:
    report = _systemic_case(
        [
            DreamFixProposal(
                fix_id="fix-partial",
                cause_key="shared-cause",
                scope=DreamFixScope.SHARED,
                target_agents=("alpha", "beta"),
                summary="shared but gamma left out",
                reference="PR #4",
            )
        ]
    )
    assert report.verdict is DreamVerdict.OPEN
    assert any("no shared fix covering" in f for f in report.findings)


def test_fix_scope_target_counts_enforced() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        DreamFixProposal("f", "c", DreamFixScope.PER_AGENT, ("a", "b"), "s", "PR #1")
    with pytest.raises(ValueError, match="at least two"):
        DreamFixProposal("f", "c", DreamFixScope.SHARED, ("a",), "s", "PR #1")
    with pytest.raises(ValueError, match="duplicate target"):
        DreamFixProposal("f", "c", DreamFixScope.SHARED, ("a", "a"), "s", "PR #1")


# --- input-shape refusals ---------------------------------------------


def test_unsampled_recomputation_refused_as_cherry_pick() -> None:
    pop, plan = _pop(), _plan()
    sampled_ids = {r.answer_id for r in systematic_dream_sample(pop, plan)}
    unsampled = next(r for r in pop if r.answer_id not in sampled_ids)
    recomps = _agreeing(pop, plan) + [
        DreamRecomputation(
            answer_id=unsampled.answer_id,
            recomputed_answer=unsampled.original_answer,
        )
    ]
    with pytest.raises(ValueError, match="unsampled"):
        run_dream_replay(pop, plan, recomps, run_date=RUN_DATE)


def test_classification_for_agreeing_answer_refused() -> None:
    pop, plan = _pop(), _plan()
    recomps = _agreeing(pop, plan)
    with pytest.raises(ValueError, match="agreeing"):
        run_dream_replay(
            pop, plan, recomps,
            classifications=[_regression(recomps[0].answer_id)],
            run_date=RUN_DATE,
        )


def test_fix_for_unknown_cause_refused() -> None:
    pop, plan = _pop(), _plan()
    with pytest.raises(ValueError, match="cause registry"):
        run_dream_replay(
            pop,
            plan,
            _agreeing(pop, plan),
            fixes=[
                DreamFixProposal("f", "nope", DreamFixScope.SHARED, ("alpha", "beta"), "s", "PR #1")
            ],
            run_date=RUN_DATE,
        )


def test_recomputation_shape_enforced() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        DreamRecomputation(answer_id="a-1")
    with pytest.raises(ValueError, match="exactly one"):
        DreamRecomputation(answer_id="a-1", recomputed_answer="x", error="y")


# --- case file, audit, example ----------------------------------------


def test_example_case_closes_and_audits() -> None:
    case = dream_case_from_json(EXAMPLE.read_text(encoding="utf-8"))
    report = run_dream_case(case)
    assert report.verdict is DreamVerdict.CLOSED
    assert report.systemic_causes == ("stale-tool-schema",)
    assert report.disagreements == 4
    assert report.disagreement_rate == pytest.approx(4 / 6)
    assert audit_dream(case, report).ok


def test_audit_catches_a_hand_picked_sample() -> None:
    case = dream_case_from_json(EXAMPLE.read_text(encoding="utf-8"))
    report = run_dream_case(case)
    forged = replace(report, sampled_ids=report.sampled_ids[::-1])
    audit = audit_dream(case, forged)
    assert not audit.ok
    assert any("systematic selection" in f for f in audit.findings)


def test_case_json_is_strict() -> None:
    doc = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    doc["plan"]["sample_size"] = True
    with pytest.raises(TypeError, match="must be an int"):
        dream_case_from_json(json.dumps(doc))
    doc = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    doc["classifications"][0]["kind"] = "vibes"
    with pytest.raises(ValueError, match="taxonomy"):
        dream_case_from_json(json.dumps(doc))
    doc = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    doc["extra"] = 1
    with pytest.raises(ValueError, match="exactly"):
        dream_case_from_json(json.dumps(doc))


def test_disagreement_rate_excludes_recompute_failures() -> None:
    pop, plan = _pop(), _plan()
    recomps = _agreeing(pop, plan)
    recomps[0] = DreamRecomputation(
        answer_id=recomps[0].answer_id, error="TimeoutError during recompute"
    )
    recomps[1] = DreamRecomputation(
        answer_id=recomps[1].answer_id, recomputed_answer="drifted"
    )
    report = run_dream_replay(pop, plan, recomps, run_date=RUN_DATE)
    assert report.recompute_failures == 1
    assert report.disagreements == 1
    assert report.disagreement_rate == pytest.approx(1 / 5)


def test_all_recomputations_missing_reports_no_rate() -> None:
    pop, plan = _pop(), _plan()
    report = run_dream_replay(pop, plan, (), run_date=RUN_DATE)
    assert report.verdict is DreamVerdict.OPEN
    assert report.recompute_failures == plan.sample_size
    assert report.disagreement_rate is None


def test_live_empty_answer_is_named_error_not_crash() -> None:
    pop, plan = _pop(), _plan()
    report = run_dream_replay_live(pop, plan, lambda view: "", run_date=RUN_DATE)
    assert report.verdict is DreamVerdict.OPEN
    assert report.recompute_failures == plan.sample_size
    assert all(
        d.recompute_error == "empty or non-string recomputed answer"
        for d in report.diffs
    )


def test_fix_without_reference_refused() -> None:
    with pytest.raises(ValueError, match="reference"):
        DreamFixProposal(
            "f", "c", DreamFixScope.SHARED, ("a", "b"), "summary", "  "
        )


def test_live_view_never_carries_original_answer() -> None:
    pop, plan = _pop(), _plan()
    seen: list[object] = []

    def recompute(view) -> str:
        seen.append(view)
        assert not hasattr(view, "original_answer")
        return "fresh answer"

    run_dream_replay_live(pop, plan, recompute, run_date=RUN_DATE)
    assert len(seen) == plan.sample_size


def test_cause_canonicalization_and_registry() -> None:
    pop, plan = _pop(), _plan()
    recomps = _agreeing(pop, plan)
    sampled = systematic_dream_sample(pop, plan)
    by_agent: dict[str, DreamHistoricalAnswer] = {}
    for record in sampled:
        by_agent.setdefault(record.agent_id, record)
    targets = [by_agent["alpha"], by_agent["gamma"]]
    recomps = [
        DreamRecomputation(answer_id=r.answer_id, recomputed_answer="degraded")
        if r.answer_id in {t.answer_id for t in targets}
        else r
        for r in recomps
    ]
    # Same cause, spelled two ways: still systemic.
    classifications = [
        _regression(targets[0].answer_id, "Shared Cause"),
        _regression(targets[1].answer_id, "shared_cause"),
    ]
    report = run_dream_replay(pop, plan, recomps, classifications, run_date=RUN_DATE)
    assert report.systemic_causes == ("shared-cause",)
    # Undeclared cause refused.
    with pytest.raises(ValueError, match="cause registry"):
        run_dream_replay(
            pop, plan, recomps,
            classifications=[_regression(targets[0].answer_id, "invented")],
            run_date=RUN_DATE,
        )


def test_audit_binds_verdict_to_evidence() -> None:
    case = dream_case_from_json(EXAMPLE.read_text(encoding="utf-8"))
    report = run_dream_case(case)
    forged_diffs = tuple(
        replace(d, agreed=True, classification=None) for d in report.diffs
    )
    forged = replace(report, diffs=forged_diffs, findings=())
    audit = audit_dream(case, forged)
    assert not audit.ok
    assert any("diffs do not recount" in f for f in audit.findings)


def test_phantom_fix_target_refused() -> None:
    pop, plan = _pop(), _plan()
    recomps = _agreeing(pop, plan)
    target = recomps[0]
    recomps[0] = DreamRecomputation(
        answer_id=target.answer_id, recomputed_answer="degraded"
    )
    with pytest.raises(ValueError, match="not in the population"):
        run_dream_replay(
            pop, plan, recomps,
            classifications=[_regression(target.answer_id)],
            fixes=[
                DreamFixProposal(
                    "f", "cause-a", DreamFixScope.SHARED,
                    ("alpha", "phantom"), "s", "PR #1",
                )
            ],
            run_date=RUN_DATE,
        )


def test_off_cadence_run_does_not_close() -> None:
    case = dream_case_from_json(EXAMPLE.read_text(encoding="utf-8"))
    early = replace(case, run_date="2026-12-13", last_run_date="2026-12-12")
    report = run_dream_case(early)
    assert report.verdict is DreamVerdict.OPEN
    assert any("off-cadence" in f for f in report.findings)


def test_duplicate_json_keys_refused() -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    dup = text.replace('"plan":', '"plan": {}, "plan":', 1)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        dream_case_from_json(dup)


def test_systemic_bar_above_agent_count_refused() -> None:
    pop = _pop()
    with pytest.raises(ValueError, match="systemic_min_agents"):
        run_dream_replay(pop, _plan(systemic_min_agents=99), (), run_date=RUN_DATE)


def test_case_run_date_is_required() -> None:
    doc = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    doc["run_date"] = None
    with pytest.raises(TypeError, match="run_date"):
        dream_case_from_json(json.dumps(doc))


def test_bad_run_date_is_named_error() -> None:
    case = dream_case_from_json(EXAMPLE.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="run_date must be an ISO date"):
        run_dream_case(replace(case, run_date="garbage"))


def test_single_agent_population_runs() -> None:
    pop = _pop(agents=("solo",), per=4)
    plan = _plan(sample_size=2)
    report = run_dream_replay(
        pop, plan, _agreeing(pop, plan), run_date=RUN_DATE
    )
    assert report.verdict is DreamVerdict.CLOSED
    assert report.systemic_causes == ()


def test_future_recorded_answers_do_not_close() -> None:
    case = dream_case_from_json(EXAMPLE.read_text(encoding="utf-8"))
    future = replace(
        case,
        population=tuple(
            replace(r, recorded_at="2027-06-01") for r in case.population
        ),
    )
    report = run_dream_case(future)
    assert report.verdict is DreamVerdict.OPEN
    assert any("future records" in f for f in report.findings)


def test_fix_reference_must_be_checkable() -> None:
    with pytest.raises(ValueError, match="checkable"):
        DreamFixProposal(
            "f", "c", DreamFixScope.SHARED, ("a", "b"), "s", "x"
        )
