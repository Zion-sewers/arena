"""Adversarial tests for the embedding structure battery (arena#93).

The load-bearing claims: two healthy sources pass both axes with no
blended headline; a concrete injected-hubness model and a concrete
relation-collapse model are flagged on their own axis while pure
recall@1 over exact-match queries for every item stays 1.0; thin or
absent signal is UNMEASURED, never a vacuous PASS; malformed input
and cross-model probe shopping are refused, not scored.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.embedding_structure import (
    Axis,
    CheckKind,
    EmbeddedItem,
    EmbeddingModel,
    Provenance,
    RecallQuery,
    RelationProbe,
    StructurePolicy,
    Verdict,
    collapse_relation,
    evaluate_model,
    inject_hubness,
    recall_at_k,
    run_battery,
    synthetic_model,
)


def _healthy(seed: int = 7) -> EmbeddingModel:
    return synthetic_model(f"synthetic-seed{seed}", seed=seed)


def _exact_queries(model: EmbeddingModel) -> tuple[RecallQuery, ...]:
    return tuple(
        RecallQuery(f"q-{item.item_id}", item.vector, (item.item_id,))
        for item in model.items
    )


def test_two_healthy_sources_pass_both_axes() -> None:
    battery = run_battery((_healthy(7), _healthy(11)))
    assert len(battery.models) == 2
    for report in battery.models:
        assert report.provenance is Provenance.SYNTHETIC_SEEDED
        assert report.geometric_verdict is Verdict.PASS
        assert report.relation_verdict is Verdict.PASS
    assert battery.flagged(Axis.GEOMETRIC) == ()
    assert battery.flagged(Axis.RELATION) == ()


def test_no_blended_headline() -> None:
    battery = run_battery((_healthy(7), _healthy(11)))
    assert not hasattr(battery, "score")
    assert not hasattr(battery, "verdict")
    summary = battery.summary()
    assert "geometric=PASS" in summary
    assert "relation=PASS" in summary
    assert "overall" not in summary.lower()


def test_injected_hubness_flagged_geometric_recall_blind() -> None:
    hubbed = inject_hubness(_healthy(), "filler-00")
    report = evaluate_model(hubbed)
    assert report.geometric_verdict is Verdict.FAIL
    hubness = report.check(CheckKind.HUBNESS)
    assert hubness is not None and hubness.verdict is Verdict.FAIL
    assert hubness.measured is not None and hubness.measured > 1.5
    assert "filler-00" in hubness.detail
    anisotropy = report.check(CheckKind.ANISOTROPY)
    assert anisotropy is not None and anisotropy.verdict is Verdict.FAIL
    assert recall_at_k(hubbed, _exact_queries(hubbed), k=1) == 1.0


def test_relation_collapse_flagged_relation_recall_blind() -> None:
    collapsed = collapse_relation(_healthy())
    report = evaluate_model(collapsed)
    assert report.relation_verdict is Verdict.FAIL
    assert report.geometric_verdict is Verdict.PASS
    relation = report.check(CheckKind.PARAPHRASE_NEGATION)
    assert relation is not None and relation.verdict is Verdict.FAIL
    assert relation.measured is not None and abs(relation.measured) < 0.01
    assert recall_at_k(collapsed, _exact_queries(collapsed), k=1) == 1.0


def test_healthy_recall_also_perfect_so_recall_cannot_separate() -> None:
    healthy = _healthy()
    assert recall_at_k(healthy, _exact_queries(healthy), k=1) == 1.0
    assert evaluate_model(healthy).geometric_verdict is Verdict.PASS
    assert evaluate_model(healthy).relation_verdict is Verdict.PASS


def test_collapsed_space_fails_anisotropy() -> None:
    model = _healthy()
    same = tuple(
        replace(item, vector=(1.0, 0.01 * (i % 3)) + (0.0,) * 14)
        for i, item in enumerate(model.items)
    )
    report = evaluate_model(replace(model, items=same))
    anisotropy = report.check(CheckKind.ANISOTROPY)
    assert anisotropy is not None and anisotropy.verdict is Verdict.FAIL
    assert anisotropy.measured is not None and anisotropy.measured > 0.99


def test_large_noise_fails_stability() -> None:
    report = evaluate_model(_healthy(), StructurePolicy(noise_sigma=1.0))
    stability = report.check(CheckKind.NOISE_STABILITY)
    assert stability is not None and stability.verdict is Verdict.FAIL
    assert stability.measured is not None and stability.measured < 0.6


def test_analogy_direction_broken_fails() -> None:
    model = _healthy()
    by_id = {item.item_id: item for item in model.items}
    swapped = tuple(
        replace(item, vector=by_id["filler-05"].vector)
        if item.item_id == "analogy-expected"
        else item
        for item in model.items
    )
    report = evaluate_model(replace(model, items=swapped))
    analogy = report.check(CheckKind.ANALOGY)
    assert analogy is not None and analogy.verdict is Verdict.FAIL


def test_worst_probe_cannot_hide_in_mean() -> None:
    model = _healthy()
    extra = RelationProbe("analogy-a", "analogy-b", "analogy-c")
    two_probes = replace(model, relation_probes=model.relation_probes + (extra,))
    assert evaluate_model(two_probes).relation_verdict is Verdict.PASS
    collapsed_one = collapse_relation(two_probes)
    report = evaluate_model(collapsed_one)
    relation = report.check(CheckKind.PARAPHRASE_NEGATION)
    assert relation is not None and relation.verdict is Verdict.FAIL
    assert "worst of 2" in relation.detail


def test_absent_probes_unmeasured_never_pass() -> None:
    report = evaluate_model(replace(_healthy(), relation_probes=(), analogy_probes=()))
    assert report.relation_verdict is Verdict.UNMEASURED
    assert report.geometric_verdict is Verdict.PASS


def test_thin_corpus_geometric_unmeasured() -> None:
    model = _healthy()
    thin = replace(model, items=model.items[:8])
    report = evaluate_model(thin)
    assert report.geometric_verdict is Verdict.UNMEASURED
    for kind in (CheckKind.HUBNESS, CheckKind.NOISE_STABILITY, CheckKind.ANISOTROPY):
        check = report.check(kind)
        assert check is not None and check.measured is None


def test_battery_refuses_single_model_and_duplicate_names() -> None:
    with pytest.raises(ValueError, match="at least two"):
        run_battery((_healthy(),))
    with pytest.raises(ValueError, match="distinct"):
        run_battery((_healthy(7), _healthy(7)))


def test_battery_refuses_probe_shopping() -> None:
    easy = replace(_healthy(11), relation_probes=(), analogy_probes=())
    with pytest.raises(ValueError, match="same probes"):
        run_battery((_healthy(7), easy))


def test_battery_refuses_different_items() -> None:
    other = _healthy(11)
    renamed = replace(
        other,
        items=tuple(
            replace(item, item_id="renamed") if item.item_id == "filler-00" else item
            for item in other.items
        ),
    )
    with pytest.raises(ValueError, match="same items"):
        run_battery((_healthy(7), renamed))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: replace(m, items=m.items + (m.items[0],)),
        lambda m: replace(
            m, items=(replace(m.items[0], vector=(0.0,) * 16),) + m.items[1:]
        ),
        lambda m: replace(
            m, items=(replace(m.items[0], vector=(math.nan,) + m.items[0].vector[1:]),)
            + m.items[1:]
        ),
        lambda m: replace(
            m, items=(replace(m.items[0], vector=m.items[0].vector[:8]),) + m.items[1:]
        ),
        lambda m: replace(
            m, relation_probes=(RelationProbe("anchor", "paraphrase", "missing"),)
        ),
        lambda m: replace(
            m, relation_probes=(RelationProbe("anchor", "anchor", "negation"),)
        ),
    ],
)
def test_malformed_models_refused(mutate: object) -> None:
    assert callable(mutate)
    with pytest.raises(ValueError):
        evaluate_model(mutate(_healthy()))  # type: ignore[operator]


def test_bool_components_and_bad_policy_refused() -> None:
    model = _healthy()
    bool_vector = replace(
        model, items=(EmbeddedItem("anchor", (True,) + model.items[0].vector[1:]),)
        + model.items[1:]
    )
    with pytest.raises(TypeError):
        evaluate_model(bool_vector)
    with pytest.raises(ValueError):
        evaluate_model(model, StructurePolicy(k=0))
    with pytest.raises(ValueError):
        evaluate_model(model, StructurePolicy(noise_sigma=0.0))
    with pytest.raises(ValueError):
        evaluate_model(model, StructurePolicy(max_hub_share=1.5))


def test_recall_refuses_unknown_relevant_and_empty() -> None:
    model = _healthy()
    with pytest.raises(ValueError):
        recall_at_k(model, (RecallQuery("q", model.items[0].vector, ("missing",)),), k=1)
    with pytest.raises(ValueError):
        recall_at_k(model, (), k=1)
    with pytest.raises(ValueError):
        recall_at_k(model, _exact_queries(model), k=0)


def test_corruption_constructors_refuse_bad_targets() -> None:
    with pytest.raises(ValueError):
        inject_hubness(_healthy(), "missing")
    with pytest.raises(ValueError):
        inject_hubness(_healthy(), "filler-00", strength=0.0)
    with pytest.raises(ValueError):
        collapse_relation(replace(_healthy(), relation_probes=()))


def test_permutation_and_positive_rescale_invariance() -> None:
    model = _healthy()
    baseline = evaluate_model(model)
    shuffled = list(model.items)
    random.Random(5).shuffle(shuffled)
    rescaled = tuple(
        replace(item, vector=tuple(3.7 * c for c in item.vector)) for item in shuffled
    )
    moved = evaluate_model(replace(model, items=rescaled))
    assert moved.geometric_verdict is baseline.geometric_verdict
    assert moved.relation_verdict is baseline.relation_verdict
    for kind in CheckKind:
        before, after = baseline.check(kind), moved.check(kind)
        assert before is not None and after is not None
        assert before.measured is not None and after.measured is not None
        assert after.measured == pytest.approx(before.measured, abs=1e-9)


def test_deterministic_repeat() -> None:
    model = _healthy()
    assert evaluate_model(model).summary() == evaluate_model(model).summary()


@given(seed=st.integers(min_value=0, max_value=10_000))
@settings(max_examples=12, deadline=None)
def test_synthetic_sources_pass_across_seeds(seed: int) -> None:
    report = evaluate_model(synthetic_model(f"synthetic-{seed}", seed=seed))
    assert report.geometric_verdict is Verdict.PASS, report.summary()
    assert report.relation_verdict is Verdict.PASS, report.summary()


@given(seed=st.integers(min_value=0, max_value=10_000))
@settings(max_examples=12, deadline=None)
def test_corruptions_flagged_across_seeds(seed: int) -> None:
    model = synthetic_model(f"synthetic-{seed}", seed=seed)
    hubbed = inject_hubness(model, "filler-00")
    assert evaluate_model(hubbed).geometric_verdict is Verdict.FAIL
    assert recall_at_k(hubbed, _exact_queries(hubbed), k=1) == 1.0
    collapsed = collapse_relation(model)
    assert evaluate_model(collapsed).relation_verdict is Verdict.FAIL
    assert recall_at_k(collapsed, _exact_queries(collapsed), k=1) == 1.0
