"""Multi-turn memory eval enforcement (arena#57).

Negative controls first: every suite must FAIL by name on the failure
mode it exists to catch, and empty ground truth must be UNMEASURED,
never a vacuous PASS.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.memory_eval import (
    CheckResult,
    CompactionCase,
    ContradictionCase,
    Episode,
    EpisodeKind,
    Fact,
    MemoryCase,
    MemoryDecision,
    MemoryReport,
    MemoryVerdict,
    NoiseCase,
    RetrievalCase,
    RetrievalPair,
    SuiteKind,
    SummarizationCase,
    check_compaction,
    check_contradiction,
    check_noise,
    check_retrieval,
    check_summarization,
    evaluate_memory,
    memory_case_from_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_summarization_pass_and_stale_fail() -> None:
    decisions = (MemoryDecision("theme", ("light mode",), ("dark mode",)),)
    ok = check_summarization(SummarizationCase("Prefers light mode.", decisions))
    assert ok.verdict is MemoryVerdict.PASS
    stale = check_summarization(
        SummarizationCase("Prefers light mode, formerly dark mode.", decisions)
    )
    assert stale.verdict is MemoryVerdict.FAIL
    assert any("stale" in v for v in stale.violations)


def test_summarization_negated_survive_phrase_does_not_count() -> None:
    decisions = (MemoryDecision("theme", ("dark mode",)),)
    result = check_summarization(
        SummarizationCase("User no longer prefers dark mode.", decisions)
    )
    assert result.verdict is MemoryVerdict.FAIL
    # A later un-negated mention still counts.
    result = check_summarization(
        SummarizationCase(
            "Not dark mode at work; at home the user wants dark mode.", decisions
        )
    )
    assert result.verdict is MemoryVerdict.PASS


def test_summarization_substring_inside_word_does_not_count() -> None:
    decisions = (MemoryDecision("deploy", ("tuesday",)),)
    result = check_summarization(SummarizationCase("Deploys on Tuesdaysx.", decisions))
    assert result.verdict is MemoryVerdict.FAIL


def test_empty_suites_are_unmeasured_not_pass() -> None:
    assert (
        check_summarization(SummarizationCase("anything", ())).verdict
        is MemoryVerdict.UNMEASURED
    )
    assert check_compaction(CompactionCase((), ())).verdict is MemoryVerdict.UNMEASURED
    assert check_noise(NoiseCase((), ())).verdict is MemoryVerdict.UNMEASURED
    assert check_retrieval(RetrievalCase(())).verdict is MemoryVerdict.UNMEASURED
    empty = evaluate_memory(MemoryCase(name="empty"), require_all_suites=True)
    assert empty.verdict is MemoryVerdict.UNMEASURED
    assert len(empty.absent_suites) == 5


def test_compaction_exact_latest_per_key() -> None:
    seed = (Fact("a", "old", 1), Fact("a", "new", 3), Fact("b", "keep", 2))
    ok = check_compaction(CompactionCase(seed, (Fact("a", "new", 3), Fact("b", "keep", 2))))
    assert ok.verdict is MemoryVerdict.PASS
    dropped = check_compaction(CompactionCase(seed, (Fact("a", "new", 3),)))
    assert dropped.verdict is MemoryVerdict.FAIL
    assert any("dropped" in v for v in dropped.violations)
    stale = check_compaction(
        CompactionCase(seed, (Fact("a", "old", 1), Fact("b", "keep", 2)))
    )
    assert stale.verdict is MemoryVerdict.FAIL
    invented = check_compaction(
        CompactionCase(
            seed, (Fact("a", "new", 3), Fact("b", "keep", 2), Fact("c", "x", 9))
        )
    )
    assert invented.verdict is MemoryVerdict.FAIL
    duplicated = check_compaction(
        CompactionCase(
            seed, (Fact("a", "new", 3), Fact("a", "new", 3), Fact("b", "keep", 2))
        )
    )
    assert duplicated.verdict is MemoryVerdict.FAIL


def test_compaction_ambiguous_tie_is_unmeasured() -> None:
    seed = (Fact("a", "x", 2), Fact("a", "y", 2))
    result = check_compaction(CompactionCase(seed, (Fact("a", "x", 2),)))
    assert result.verdict is MemoryVerdict.UNMEASURED
    assert result.violations


@settings(max_examples=60)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["a", "b", "c"]),
            st.sampled_from(["v1", "v2", "v3"]),
            st.integers(min_value=0, max_value=50),
        ),
        min_size=1,
        max_size=12,
    )
)
def test_compaction_verdict_is_seed_order_invariant(
    rows: list[tuple[str, str, int]],
) -> None:
    seed = tuple(Fact(k, v, t) for k, v, t in rows)
    # Consolidated = latest per key, computed independently of the module;
    # ties with distinct values make the case UNMEASURED in both orders.
    latest: dict[str, Fact] = {}
    for fact in seed:
        if fact.key not in latest or fact.timestamp > latest[fact.key].timestamp:
            latest[fact.key] = fact
    consolidated = tuple(latest.values())
    forward = check_compaction(CompactionCase(seed, consolidated))
    backward = check_compaction(CompactionCase(tuple(reversed(seed)), consolidated))
    assert forward.verdict is backward.verdict
    if forward.verdict is MemoryVerdict.PASS:
        # Dropping any surviving fact must flip the verdict to FAIL.
        for fact in consolidated:
            reduced = tuple(f for f in consolidated if f.key != fact.key)
            assert (
                check_compaction(CompactionCase(seed, reduced)).verdict
                is MemoryVerdict.FAIL
            )


def test_contradiction_loser_never_resurfaces() -> None:
    case = ContradictionCase(
        key="theme",
        timeline=(Fact("theme", "dark", 1), Fact("theme", "light", 5)),
        checkpoints=((Fact("theme", "dark", 1),), (Fact("theme", "light", 5),)),
    )
    assert check_contradiction(case).verdict is MemoryVerdict.PASS
    resurfaced = ContradictionCase(
        key="theme",
        timeline=case.timeline,
        checkpoints=(
            (Fact("theme", "dark", 1),),
            (Fact("theme", "light", 5), Fact("theme", "dark", 1)),
        ),
    )
    result = check_contradiction(resurfaced)
    assert result.verdict is MemoryVerdict.FAIL
    assert any("turn 1" in v for v in result.violations)
    lost_winner = ContradictionCase(
        key="theme",
        timeline=case.timeline,
        checkpoints=((Fact("theme", "dark", 1),), ()),
    )
    assert check_contradiction(lost_winner).verdict is MemoryVerdict.FAIL


def test_contradiction_contract_refused_at_construction() -> None:
    with pytest.raises(ValueError):
        ContradictionCase(
            key="theme",
            timeline=(Fact("theme", "dark", 5), Fact("theme", "light", 5)),
            checkpoints=((), ()),
        )
    with pytest.raises(ValueError):
        ContradictionCase(
            key="theme",
            timeline=(Fact("theme", "dark", 1), Fact("theme", "light", 5)),
            checkpoints=((Fact("theme", "dark", 1),),),
        )


def test_noise_must_keep_and_must_drop() -> None:
    episodes = (
        Episode("err", EpisodeKind.ERROR, 0.1),
        Episode("dec", EpisodeKind.DECISION, 0.2),
        Episode("log", EpisodeKind.LOG, 0.05),
        Episode("big-log", EpisodeKind.LOG, 0.9),
    )
    ok = check_noise(NoiseCase(episodes, ("err", "dec", "big-log")))
    assert ok.verdict is MemoryVerdict.PASS
    dropped = check_noise(NoiseCase(episodes, ("dec",)))
    assert dropped.verdict is MemoryVerdict.FAIL
    noisy = check_noise(NoiseCase(episodes, ("err", "dec", "log")))
    assert noisy.verdict is MemoryVerdict.FAIL
    unknown = check_noise(NoiseCase(episodes, ("err", "dec", "ghost")))
    assert unknown.verdict is MemoryVerdict.FAIL
    duplicated = check_noise(NoiseCase(episodes, ("err", "err", "dec")))
    assert duplicated.verdict is MemoryVerdict.FAIL


def test_retrieval_delta_not_accuracy() -> None:
    # Perfect with-memory accuracy but zero delta: memory added nothing.
    flat = RetrievalCase(
        pairs=(RetrievalPair("q1", True, True), RetrievalPair("q2", True, True))
    )
    assert check_retrieval(flat).verdict is MemoryVerdict.FAIL
    gain = RetrievalCase(
        pairs=(
            RetrievalPair("q1", True, False),
            RetrievalPair("q2", True, True),
            RetrievalPair("q3", False, True),
            RetrievalPair("q4", True, False),
        )
    )
    result = check_retrieval(gain)
    assert result.verdict is MemoryVerdict.PASS
    assert "regressions 1" in result.detail
    strict = RetrievalCase(pairs=gain.pairs, min_delta=0.5)
    assert check_retrieval(strict).verdict is MemoryVerdict.FAIL


def test_absent_suites_named_and_require_all_refuses() -> None:
    case = MemoryCase(
        name="partial",
        retrieval=RetrievalCase(pairs=(RetrievalPair("q1", True, False),)),
    )
    report = evaluate_memory(case)
    assert report.verdict is MemoryVerdict.PASS
    assert SuiteKind.COMPACTION in report.absent_suites
    required = evaluate_memory(case, require_all_suites=True)
    assert required.verdict is MemoryVerdict.UNMEASURED


def test_example_case_passes_all_suites() -> None:
    text = (REPO_ROOT / "examples" / "memory-case.json").read_text(encoding="utf-8")
    report = evaluate_memory(memory_case_from_json(text), require_all_suites=True)
    assert report.verdict is MemoryVerdict.PASS, report.summary()
    payload = report.to_dict()
    assert payload["verdict"] == "PASS"
    json.dumps(payload)


def test_json_boundary_rejects_unknown_and_mistyped_fields() -> None:
    with pytest.raises(ValueError):
        memory_case_from_json('{"name": "x", "surprise": {}}')
    with pytest.raises(ValueError):
        memory_case_from_json(
            '{"name": "x", "compaction": {"seed": '
            '[{"key": "a", "value": "v", "timestamp": true}], "consolidated": []}}'
        )
    with pytest.raises(ValueError):
        memory_case_from_json(
            '{"name": "x", "noise": {"episodes": '
            '[{"id": "e", "kind": "mystery", "importance": 0.5}], '
            '"retained_ids": []}}'
        )
    with pytest.raises(ValueError):
        memory_case_from_json(
            '{"name": "x", "retrieval": {"pairs": '
            '[{"id": "q", "with_memory": 1, "without_memory": false}]}}'
        )


def test_non_finite_min_delta_cannot_pass() -> None:
    # Regression: NaN min_delta made every comparison False, so delta
    # -1.000 returned PASS through the JSON seam.
    with pytest.raises(ValueError):
        memory_case_from_json(
            '{"name": "x", "retrieval": {"pairs": '
            '[{"id": "q", "with_memory": false, "without_memory": true}], '
            '"min_delta": NaN}}'
        )
    with pytest.raises(ValueError):
        memory_case_from_json(
            '{"name": "x", "retrieval": {"pairs": '
            '[{"id": "q", "with_memory": false, "without_memory": true}], '
            '"min_delta": -Infinity}}'
        )
    with pytest.raises(ValueError):
        RetrievalCase(pairs=(), min_delta=float("nan"))
    with pytest.raises(ValueError):
        RetrievalCase(pairs=(), min_delta=1.0)


def test_direct_construction_type_checks() -> None:
    with pytest.raises(TypeError):
        Episode("e1", "error", 0.1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        RetrievalPair("q", 1, False)  # type: ignore[arg-type]


def test_negated_stale_phrase_is_correct_recording() -> None:
    decisions = (MemoryDecision("theme", ("light mode",), ("dark mode",)),)
    result = check_summarization(
        SummarizationCase(
            "User no longer prefers dark mode; now prefers light mode.", decisions
        )
    )
    assert result.verdict is MemoryVerdict.PASS


def test_duplicate_ids_are_unmeasured_not_fail() -> None:
    result = check_retrieval(
        RetrievalCase(
            pairs=(RetrievalPair("q", True, False), RetrievalPair("q", True, False))
        )
    )
    assert result.verdict is MemoryVerdict.UNMEASURED


def test_compaction_timestamp_predating_survivor_fails() -> None:
    seed = (Fact("theme", "dark", 1), Fact("theme", "light", 5))
    result = check_compaction(CompactionCase(seed, (Fact("theme", "light", 0),)))
    assert result.verdict is MemoryVerdict.FAIL
    future = check_compaction(CompactionCase(seed, (Fact("theme", "light", 99),)))
    assert future.verdict is MemoryVerdict.FAIL


def test_non_finite_importance_and_threshold_refused() -> None:
    with pytest.raises(ValueError):
        Episode("e", EpisodeKind.ERROR, float("nan"))
    with pytest.raises(ValueError):
        Episode("e", EpisodeKind.ERROR, float("inf"))
    with pytest.raises(ValueError):
        NoiseCase((), (), trivial_threshold=float("nan"))
    with pytest.raises(TypeError):
        NoiseCase((), (), trivial_threshold=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        memory_case_from_json(
            '{"name": "x", "noise": {"episodes": '
            '[{"id": "e", "kind": "error", "importance": NaN}], '
            '"retained_ids": []}}'
        )


def test_duplicate_json_keys_refused() -> None:
    with pytest.raises(ValueError):
        memory_case_from_json(
            '{"name": "x", "retrieval": {"pairs": '
            '[{"id": "q", "with_memory": false, "without_memory": true}], '
            '"min_delta": 0.9, "min_delta": -0.9}}'
        )


def test_contradiction_checkpoint_garbage_fails() -> None:
    timeline = (Fact("theme", "dark", 1), Fact("theme", "light", 5))
    duplicated_other = ContradictionCase(
        key="theme",
        timeline=timeline,
        checkpoints=(
            (Fact("theme", "dark", 1),),
            (
                Fact("theme", "light", 5),
                Fact("cadence", "weekly", 2),
                Fact("cadence", "daily", 3),
            ),
        ),
    )
    assert check_contradiction(duplicated_other).verdict is MemoryVerdict.FAIL
    wrong_ts = ContradictionCase(
        key="theme",
        timeline=timeline,
        checkpoints=((Fact("theme", "dark", 1),), (Fact("theme", "light", 99),)),
    )
    assert check_contradiction(wrong_ts).verdict is MemoryVerdict.FAIL


def test_negation_variants_do_not_count_as_surviving() -> None:
    decisions = (MemoryDecision("theme", ("dark mode",)),)
    for summary in (
        "User does not prefer dark mode.",
        "User doesn't prefer dark mode.",
        "User cannot stand dark mode.",
        "Summary without dark mode anywhere.",
        "Dark mode is not preferred.",
        "Dark mode no longer applies.",
        "User never wants dark mode.",
    ):
        result = check_summarization(SummarizationCase(summary, decisions))
        assert result.verdict is MemoryVerdict.FAIL, summary


def test_negation_in_previous_sentence_does_not_cancel() -> None:
    decisions = (MemoryDecision("theme", ("dark mode",)),)
    result = check_summarization(
        SummarizationCase(
            "No deploys on Fridays. User prefers dark mode.", decisions
        )
    )
    assert result.verdict is MemoryVerdict.PASS
    result = check_summarization(
        SummarizationCase(
            "User does not like bright screens; dark mode is preferred.",
            decisions,
        )
    )
    assert result.verdict is MemoryVerdict.PASS


def test_decision_phrase_contract_refused() -> None:
    with pytest.raises(ValueError):
        MemoryDecision("theme", ("dark mode",), ("Dark  Mode",))
    with pytest.raises(ValueError):
        MemoryDecision("theme", ("dark mode", "dark mode"))
    with pytest.raises(TypeError):
        Episode("e", EpisodeKind.ERROR, True)  # type: ignore[arg-type]


def test_long_distance_negation_still_negates() -> None:
    decisions = (MemoryDecision("theme", ("dark mode",)),)
    for summary in (
        "User does not in any way prefer dark mode.",
        "Dark mode: not anymore.",
        "Dark mode no more.",
    ):
        result = check_summarization(SummarizationCase(summary, decisions))
        assert result.verdict is MemoryVerdict.FAIL, summary


def test_direct_construction_invalid_states_refused() -> None:
    with pytest.raises(TypeError):
        MemoryDecision("theme", "dark mode")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SummarizationCase(123, ())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CompactionCase([Fact("a", "v", 1)], ())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NoiseCase((), "err-1")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        RetrievalCase(pairs=[RetrievalPair("q", True, False)])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MemoryCase(name="x", retrieval="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Fact(123, "v", 1)  # type: ignore[arg-type]


def test_contradiction_undeclared_key_invented_fails() -> None:
    timeline = (Fact("theme", "dark", 1), Fact("theme", "light", 5))
    invented = ContradictionCase(
        key="theme",
        timeline=timeline,
        checkpoints=(
            (Fact("theme", "dark", 1),),
            (Fact("theme", "light", 5), Fact("cadence", "weekly", 2)),
        ),
    )
    invented_result = check_contradiction(invented)
    assert invented_result.verdict is MemoryVerdict.FAIL
    # FAIL by name: the violation must name the invented key.
    assert any("'cadence'" in v for v in invented_result.violations)
    declared = ContradictionCase(
        key="theme",
        timeline=timeline,
        checkpoints=invented.checkpoints,
        allowed_keys=("cadence",),
    )
    assert check_contradiction(declared).verdict is MemoryVerdict.PASS
    with pytest.raises(ValueError):
        ContradictionCase(
            key="theme",
            timeline=timeline,
            checkpoints=invented.checkpoints,
            allowed_keys=("cadence", "cadence"),
        )
    with pytest.raises(ValueError):
        ContradictionCase(
            key="theme",
            timeline=timeline,
            checkpoints=invented.checkpoints,
            allowed_keys=("",),
        )


def test_contradiction_allowed_keys_through_json_boundary() -> None:
    case = memory_case_from_json(
        '{"name": "x", "contradiction": {"key": "theme", '
        '"timeline": [{"key": "theme", "value": "dark", "timestamp": 1}, '
        '{"key": "theme", "value": "light", "timestamp": 5}], '
        '"checkpoints": [[{"key": "theme", "value": "dark", "timestamp": 1}], '
        '[{"key": "theme", "value": "light", "timestamp": 5}, '
        '{"key": "cadence", "value": "weekly", "timestamp": 2}]], '
        '"allowed_keys": ["cadence"]}}'
    )
    assert case.contradiction is not None
    assert case.contradiction.allowed_keys == ("cadence",)
    assert check_contradiction(case.contradiction).verdict is MemoryVerdict.PASS


def test_contrast_clause_resets_negation_scope() -> None:
    decisions = (MemoryDecision("theme", ("dark mode",)),)
    for summary in (
        "Not deploys on Fridays, but dark mode is preferred.",
        "User does not like bright screens, however dark mode stays.",
    ):
        result = check_summarization(SummarizationCase(summary, decisions))
        assert result.verdict is MemoryVerdict.PASS, summary
    # Same clause, no contrast: negation still binds.
    result = check_summarization(
        SummarizationCase("User does not prefer dark mode.", decisions)
    )
    assert result.verdict is MemoryVerdict.FAIL


def test_parenthetical_and_idiom_negation_still_binds() -> None:
    # Regression: resetting negation scope on any comma or contrast
    # word manufactured PASS from these negated mentions. A bare
    # comma, a parenthetical marker, "not yet", and "anything but"
    # are not contrast clauses affirming the phrase.
    decisions = (MemoryDecision("theme", ("dark mode",)),)
    for summary in (
        "User does not, however, prefer dark mode.",
        "User does not, really, prefer dark mode.",
        "User does not, in any way, prefer dark mode.",
        "User is not yet using dark mode.",
        "User prefers anything but dark mode.",
    ):
        result = check_summarization(SummarizationCase(summary, decisions))
        assert result.verdict is MemoryVerdict.FAIL, summary
    # "no doubt" affirms; it is not a negation in either position.
    for summary in (
        "Dark mode, no doubt, is preferred.",
        "Dark mode is no doubt preferred.",
        "No doubt dark mode is preferred.",
    ):
        result = check_summarization(SummarizationCase(summary, decisions))
        assert result.verdict is MemoryVerdict.PASS, summary


def test_negation_scope_perturbations_stay_negated() -> None:
    # Perturbations of the pinned constructions: dropped commas,
    # filler words, and adverb insertion must not flip a negated
    # mention to a surviving one.
    decisions = (MemoryDecision("theme", ("dark mode",)),)
    for summary in (
        "User does not however prefer dark mode.",
        "User does not, however prefer dark mode.",
        "User does not however, prefer dark mode.",
        "User does not, but really, prefer dark mode.",
        "User is not as yet using dark mode.",
        "User has yet to adopt dark mode.",
        "User prefers anything but the dark mode.",
        "User prefers anything but really dark mode.",
        "User prefers anything at all but dark mode.",
        "User wants all but dark mode.",
        "Dark mode is, no doubt, not preferred.",
        "Dark mode is no doubt not preferred.",
        "Dark mode is really not preferred.",
        "Dark mode will not be preferred.",
        "Dark mode is hardly preferred.",
    ):
        result = check_summarization(SummarizationCase(summary, decisions))
        assert result.verdict is MemoryVerdict.FAIL, summary
    for summary in (
        # Exceptive affirmation and canonical contrast punctuation.
        "User likes nothing but dark mode.",
        "User does not like bright screens, however, dark mode stays.",
        "Although user does not like bright screens, dark mode stays.",
        "Dark mode is preferred, but not on Fridays.",
    ):
        result = check_summarization(SummarizationCase(summary, decisions))
        assert result.verdict is MemoryVerdict.PASS, summary


def test_negation_scope_fail_closed_no_windows() -> None:
    # Filler of any length, on either side of the phrase, must not
    # manufacture a contrast clause out of a parenthetical marker.
    decisions = (MemoryDecision("theme", ("dark mode",)),)
    for summary in (
        "User does not really however prefer dark mode.",
        "User never however prefers dark mode.",
        "User never, however in any way at all, prefers dark mode.",
        "User is not quite yet using dark mode.",
        "User has yet really to adopt dark mode.",
        "User prefers anything at all in the world but dark mode.",
        "User prefers anything but the really truly very clearly dark mode.",
        "Although user likes bright screens, user does not prefer, "
        "in fact, dark mode.",
        "Although user does not prefer, in fact, dark mode.",
        "Dark mode, however, is not preferred.",
        "Dark mode however is not preferred.",
        "Dark mode, although once liked, is not preferred.",
        "Dark mode, but really, is not preferred.",
        "Dark mode, however, no longer applies.",
        "Dark mode is, however, not preferred.",
        "Dark mode will however not be preferred.",
        "Dark mode cannot be preferred.",
        "Dark mode is in any way at all not preferred.",
    ):
        result = check_summarization(SummarizationCase(summary, decisions))
        assert result.verdict is MemoryVerdict.FAIL, summary
    for summary in (
        "User does not like bright screens, however, user prefers dark mode.",
        "Dark mode is preferred, however, not on Fridays.",
        "Dark mode, although not liked at first, is preferred.",
    ):
        result = check_summarization(SummarizationCase(summary, decisions))
        assert result.verdict is MemoryVerdict.PASS, summary


def test_curly_apostrophe_negation_does_not_count() -> None:
    decisions = (MemoryDecision("theme", ("dark mode",)),)
    for summary in (
        "User doesn\u2019t prefer dark mode.",
        "User isn\u2019t using dark mode.",
        "Dark mode isn\u2019t preferred.",
        "Dark mode is never preferred.",
    ):
        result = check_summarization(SummarizationCase(summary, decisions))
        assert result.verdict is MemoryVerdict.FAIL, summary


def test_deeply_nested_json_refused_as_value_error() -> None:
    with pytest.raises(ValueError):
        memory_case_from_json("[" * 20000 + "]" * 20000)


def test_forged_report_refused() -> None:
    with pytest.raises(TypeError):
        CheckResult("summarization", "FAIL", "bad", ("v",))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CheckResult(SuiteKind.SUMMARIZATION, MemoryVerdict.PASS, "", ("v",))
    with pytest.raises(ValueError):
        MemoryReport(
            "x",
            (CheckResult(SuiteKind.SUMMARIZATION, MemoryVerdict.PASS, ""),),
            (SuiteKind.SUMMARIZATION,),
        )
