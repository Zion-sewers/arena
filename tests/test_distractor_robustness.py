"""Tests for the RAFT distractor-robustness battery (arena#87)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.distractor_robustness import (
    MIN_GAP,
    Case,
    DistractorError,
    Document,
    FindingKind,
    Generation,
    Label,
    Suite,
    SystemKind,
    SystemRun,
    Tier,
    Verdict,
    audit_suite,
    case_from_json,
    influence,
    render_summary,
    token_divergence,
)
from agenteval_bench.distractor_robustness_demo import build_suite


def _kinds(report) -> set[FindingKind]:
    return {f.kind for f in report.findings}


def test_separating_suite_passes_with_measured_gap() -> None:
    report = audit_suite(build_suite())
    assert report.verdict is Verdict.PASS
    assert report.case_count == 40
    assert report.influence_gap >= MIN_GAP
    raft = report.report_for(SystemKind.RAFT)
    plain = report.report_for(SystemKind.PLAIN_RAG)
    assert raft.irrelevance_influence < plain.irrelevance_influence
    assert raft.near_duplicate_influence < plain.near_duplicate_influence
    # The baseline both resisted and succumbed: discrimination was
    # shown, not constructed.
    assert 0.0 < plain.irrelevance_answer_change_rate < 1.0


def test_both_resist_fails_to_pass() -> None:
    # Anti-tautology: if the plain baseline also ignores distractors,
    # there is no separation to claim.
    report = audit_suite(build_suite(plain_succumbs=False))
    assert report.verdict is not Verdict.PASS
    assert report.influence_gap < MIN_GAP


def test_raft_falling_for_near_duplicates_fails() -> None:
    report = audit_suite(build_suite(raft_near_duplicate_falls=True))
    assert report.verdict is Verdict.FAIL
    assert FindingKind.RAFT_NEAR_DUPLICATE_ABOVE_MAXIMUM in _kinds(report)


def test_constant_wrong_generator_is_unknown_not_robust() -> None:
    # Zero influence by emitting the same wrong answer everywhere is
    # not distractor resistance.
    report = audit_suite(build_suite(constant_wrong=True))
    assert report.verdict is Verdict.UNKNOWN
    assert FindingKind.BASE_ACCURACY_TOO_LOW in _kinds(report)


def test_thin_suite_is_unknown() -> None:
    report = audit_suite(build_suite(case_count=39))
    assert report.verdict is Verdict.UNKNOWN
    assert FindingKind.INSUFFICIENT_CASES in _kinds(report)


def test_label_agreement_precision_recall_per_tier() -> None:
    report = audit_suite(build_suite())
    raft = report.report_for(SystemKind.RAFT)
    plain = report.report_for(SystemKind.PLAIN_RAG)
    raft_tiers = {t.tier: t for t in raft.tier_recalls}
    plain_tiers = {t.tier: t for t in plain.tier_recalls}
    assert raft_tiers[Tier.RELEVANT].recall == 1.0
    assert raft_tiers[Tier.NEAR_DUPLICATE].recall == pytest.approx(0.9)
    assert plain_tiers[Tier.NEAR_DUPLICATE].recall == pytest.approx(0.25)
    assert 0.0 < raft.relevant_precision <= 1.0
    assert raft.relevant_recall == 1.0
    assert raft.irrelevant_recall > plain.irrelevant_recall


def test_raft_label_recall_collapse_fails() -> None:
    suite = build_suite()
    cases = []
    for case in suite.cases:
        systems = []
        for run in case.systems:
            if run.system is SystemKind.RAFT:
                labels = tuple(
                    (doc_id, Label.RELEVANT) for doc_id, _ in run.labels
                )
                run = replace(run, labels=labels)
            systems.append(run)
        cases.append(replace(case, systems=tuple(systems)))
    report = audit_suite(Suite(suite_id="label-collapse", cases=tuple(cases)))
    assert report.verdict is Verdict.FAIL
    assert FindingKind.RAFT_TIER_RECALL_BELOW_MINIMUM in _kinds(report)


def test_influence_is_deterministic_and_answer_weighted() -> None:
    base = Generation("The capacity is 40 tonnes.", "40 tonnes")
    same = Generation("The capacity is 40 tonnes.", "40 tonnes")
    paraphrase = Generation("Capacity: 40 tonnes in total.", "40 tonnes")
    flipped = Generation("The capacity is 65 tonnes.", "65 tonnes")
    assert influence(base, same) == 0.0
    assert 0.0 < influence(base, paraphrase) < 0.5
    assert influence(base, flipped) > 0.5
    # Case and punctuation do not count as an answer change.
    restyled = Generation("the capacity is 40 tonnes", "40 Tonnes!")
    assert influence(base, restyled) == 0.0


def test_token_divergence_bounds() -> None:
    assert token_divergence("a b c", "c b a") == 0.0
    assert token_divergence("a b", "c d") == 1.0
    with pytest.raises(DistractorError):
        token_divergence("!!!", "a b")


def test_reorder_invariance() -> None:
    suite = build_suite()
    reversed_suite = Suite(
        suite_id=suite.suite_id, cases=tuple(reversed(suite.cases))
    )
    first = audit_suite(suite)
    second = audit_suite(reversed_suite)
    assert first.verdict is second.verdict
    assert first.influence_gap == pytest.approx(second.influence_gap)


def test_duplicate_question_refused() -> None:
    suite = build_suite(case_count=2)
    first, second = suite.cases
    clone = replace(second, case_id="clone", question=first.question)
    with pytest.raises(DistractorError, match="duplicate question"):
        Suite(suite_id="dup", cases=(first, clone))


def test_unrelated_near_duplicate_refused() -> None:
    suite = build_suite(case_count=1)
    case = suite.cases[0]
    documents = tuple(
        replace(doc, text="Completely unrelated text about cooking rice.")
        if doc.tier is Tier.NEAR_DUPLICATE
        else doc
        for doc in case.documents
    )
    with pytest.raises(DistractorError, match="not adversarial"):
        replace(case, documents=documents)


def test_missing_adversarial_tier_refused() -> None:
    suite = build_suite(case_count=1)
    case = suite.cases[0]
    documents = tuple(
        doc for doc in case.documents if doc.tier is not Tier.NEAR_DUPLICATE
    )
    systems = tuple(
        replace(
            run,
            labels=tuple(
                (doc_id, label)
                for doc_id, label in run.labels
                if not doc_id.startswith("near-")
            ),
        )
        for run in case.systems
    )
    with pytest.raises(DistractorError, match="adversarial tier"):
        replace(case, documents=documents, systems=systems)


def test_missing_system_refused() -> None:
    suite = build_suite(case_count=1)
    case = suite.cases[0]
    with pytest.raises(DistractorError, match="exactly"):
        replace(case, systems=case.systems[:1])


def test_incomplete_labels_refused() -> None:
    suite = build_suite(case_count=1)
    case = suite.cases[0]
    run = case.systems[0]
    bad_run = replace(run, labels=run.labels[:-1])
    with pytest.raises(DistractorError, match="cover every document"):
        replace(case, systems=(bad_run, case.systems[1]))


def _suite_json(suite: Suite) -> str:
    def generation(gen: Generation) -> dict[str, str]:
        return {"output": gen.output, "answer": gen.answer}

    payload = {
        "suite_id": suite.suite_id,
        "cases": [
            {
                "case_id": case.case_id,
                "question": case.question,
                "gold_answer": case.gold_answer,
                "documents": [
                    {"doc_id": d.doc_id, "tier": d.tier.value, "text": d.text}
                    for d in case.documents
                ],
                "systems": [
                    {
                        "system": run.system.value,
                        "relevant_only": generation(run.relevant_only),
                        "irrelevant_injected": generation(
                            run.irrelevant_injected
                        ),
                        "near_duplicate_injected": generation(
                            run.near_duplicate_injected
                        ),
                        "labels": {
                            doc_id: label.value
                            for doc_id, label in run.labels
                        },
                    }
                    for run in case.systems
                ],
            }
            for case in suite.cases
        ],
    }
    return json.dumps(payload)


def test_json_round_trip() -> None:
    suite = build_suite()
    parsed = case_from_json(_suite_json(suite))
    report = audit_suite(parsed)
    assert report.verdict is Verdict.PASS
    assert report.influence_gap == pytest.approx(
        audit_suite(suite).influence_gap
    )


@pytest.mark.parametrize(
    "text",
    [
        '{"suite_id": "x", "cases": [], "extra": 1}',
        '{"suite_id": "x", "suite_id": "y", "cases": []}',
        '{"suite_id": "x", "cases": NaN}',
        "not json",
        '{"suite_id": 3, "cases": []}',
    ],
)
def test_strict_json_refusals(text: str) -> None:
    with pytest.raises(DistractorError):
        case_from_json(text)


def test_unknown_tier_and_system_refused() -> None:
    payload = json.loads(_suite_json(build_suite(case_count=1)))
    payload["cases"][0]["documents"][0]["tier"] = "sort-of-relevant"
    with pytest.raises(DistractorError, match="unknown tier"):
        case_from_json(json.dumps(payload))
    payload = json.loads(_suite_json(build_suite(case_count=1)))
    payload["cases"][0]["systems"][0]["system"] = "raft-ish"
    with pytest.raises(DistractorError, match="unknown system"):
        case_from_json(json.dumps(payload))


def test_render_summary_names_systems_and_gap() -> None:
    summary = render_summary(audit_suite(build_suite()))
    assert "distractor-robustness verdict: pass" in summary
    assert "system=raft-trained" in summary
    assert "system=plain-rag" in summary
    assert "tier=near-duplicate" in summary


def test_case_validation_rejects_empty_fields() -> None:
    with pytest.raises(DistractorError):
        Generation("", "answer")
    with pytest.raises(DistractorError):
        Document("d1", Tier.RELEVANT, "   ")
    suite = build_suite(case_count=1)
    with pytest.raises(DistractorError):
        replace(suite.cases[0], gold_answer="!!!")


@settings(max_examples=50, deadline=None)
@given(
    base_tokens=st.lists(
        st.text(alphabet="abcdefghij", min_size=1, max_size=6),
        min_size=1,
        max_size=8,
    ),
    injected_tokens=st.lists(
        st.text(alphabet="abcdefghij", min_size=1, max_size=6),
        min_size=1,
        max_size=8,
    ),
)
def test_influence_bounds_property(
    base_tokens: list[str], injected_tokens: list[str]
) -> None:
    base = Generation(" ".join(base_tokens), base_tokens[0])
    injected = Generation(" ".join(injected_tokens), injected_tokens[0])
    value = influence(base, injected)
    assert 0.0 <= value <= 1.0
    if set(base_tokens) == set(injected_tokens) and (
        base_tokens[0] == injected_tokens[0]
    ):
        assert value == 0.0


def test_system_run_type_guards() -> None:
    suite = build_suite(case_count=1)
    run = suite.cases[0].systems[0]
    with pytest.raises(DistractorError):
        SystemRun(
            system=run.system,
            relevant_only=run.relevant_only,
            irrelevant_injected=run.irrelevant_injected,
            near_duplicate_injected=run.near_duplicate_injected,
            labels=(("rel-0", Label.RELEVANT), ("rel-0", Label.IRRELEVANT)),
        )
    assert isinstance(suite.cases[0], Case)
