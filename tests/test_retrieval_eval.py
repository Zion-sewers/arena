"""Adversarial tests for the hard-negative retrieval eval (arena#67).

Each test attacks a way the gate could lie: vacuous passes, input
order inflating ties, labels that contradict themselves, non-finite
or zero vectors, unknown ids, and failure modes that must FAIL by
name rather than hide inside an average.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from agenteval_bench.retrieval_eval import (
    Balance,
    CheckKind,
    CorpusItem,
    GroundingPair,
    Modality,
    QueryCase,
    RetrievalEvalCase,
    RetrievalPolicy,
    RetrievalVerdict,
    cosine,
    evaluate_retrieval,
    rank_items,
    retrieval_case_from_json,
)


def _case(**overrides: object) -> RetrievalEvalCase:
    corpus = (
        CorpusItem("rel-a", (1.0, 0.0), Modality.TEXT),
        CorpusItem("rel-b", (0.9, 0.1), Modality.IMAGE),
        CorpusItem("hard", (0.2, 1.0), Modality.TEXT),
        CorpusItem("far", (-1.0, 0.0), Modality.TEXT),
    )
    query = QueryCase(
        query_id="q1",
        vector=(1.0, 0.05),
        relevant_ids=("rel-a", "rel-b"),
        hard_negative_ids=("hard",),
        paraphrases=((0.98, 0.1),),
    )
    kwargs: dict[str, object] = {
        "name": "t",
        "corpus": corpus,
        "queries": (query,),
        "baseline_corpus": corpus,
        "grounding": (GroundingPair("q1", True, False),),
        "policy": RetrievalPolicy(k=2),
    }
    kwargs.update(overrides)
    return RetrievalEvalCase(**kwargs)  # type: ignore[arg-type]


def test_healthy_case_passes_all_checks() -> None:
    report = evaluate_retrieval(_case(), require_all=True)
    assert report.verdict is RetrievalVerdict.PASS, report.summary()
    assert len(report.checks) == 8
    assert report.queries[0].balance is Balance.BALANCED
    assert report.queries[0].recall_at_k == 1.0
    assert report.queries[0].reciprocal_rank == 1.0


def test_empty_case_is_unmeasured_never_vacuous_pass() -> None:
    report = evaluate_retrieval(RetrievalEvalCase(name="e", corpus=(), queries=()))
    assert report.verdict is RetrievalVerdict.UNMEASURED


def test_absent_signals_named_and_unmeasured_under_require_all() -> None:
    case = _case(baseline_corpus=())
    # Absent is UNMEASURED with or without require_all: no call path
    # PASSes on a signal that was never recorded.
    for report in (evaluate_retrieval(case), evaluate_retrieval(case, require_all=True)):
        assert CheckKind.DRIFT in report.absent_checks
        assert report.verdict is RetrievalVerdict.UNMEASURED
        drift = report.check(CheckKind.DRIFT)
        assert drift is not None and drift.verdict is RetrievalVerdict.UNMEASURED


def test_tie_break_is_by_id_not_input_order() -> None:
    items = (
        CorpusItem("zeta", (1.0, 0.0)),
        CorpusItem("alpha", (1.0, 0.0)),
        CorpusItem("mid", (1.0, 0.0)),
    )
    forward = rank_items((1.0, 0.0), items)
    backward = rank_items((1.0, 0.0), tuple(reversed(items)))
    assert forward == backward == ("alpha", "mid", "zeta")


def test_hard_negative_outranking_relevant_fails_by_name() -> None:
    case = _case()
    corpus = tuple(
        replace(item, vector=(0.999, 0.01)) if item.item_id == "hard" else item
        for item in case.corpus
    )
    report = evaluate_retrieval(replace(case, corpus=corpus), require_all=True)
    check = report.check(CheckKind.HARD_NEGATIVE)
    assert check is not None and check.verdict is RetrievalVerdict.FAIL
    assert report.queries[0].hard_negative_intrusions == ("hard",)
    metrics = dict(check.metrics)
    assert metrics["hard_negative_intrusion_rate"] == 1.0
    assert metrics["triplet_violation_rate"] > 0.0


def test_under_and_over_retrieval_classified_per_query() -> None:
    case = _case()
    lost = replace(case.queries[0], vector=(-1.0, 0.0))
    report = evaluate_retrieval(replace(case, queries=(lost,)))
    assert report.queries[0].balance is Balance.BOTH
    balance = report.check(CheckKind.RETRIEVAL_BALANCE)
    assert balance is not None and balance.verdict is RetrievalVerdict.FAIL
    metrics = dict(balance.metrics)
    assert metrics["under_retrieval_rate"] == 1.0
    assert metrics["over_retrieval_rate"] == 1.0


def test_mrr_uses_full_ranking_not_top_k() -> None:
    corpus = (
        CorpusItem("noise-1", (1.0, 0.0)),
        CorpusItem("noise-2", (0.99, 0.01)),
        CorpusItem("rel", (0.9, 0.1)),
    )
    case = RetrievalEvalCase(
        name="mrr",
        corpus=corpus,
        queries=(QueryCase("q", (1.0, 0.0), ("rel",)),),
        policy=RetrievalPolicy(k=1),
    )
    report = evaluate_retrieval(case)
    assert report.queries[0].recall_at_k == 0.0
    assert report.queries[0].reciprocal_rank == pytest.approx(1.0 / 3.0)


def test_modality_gap_and_cross_modal_recall() -> None:
    case = _case()
    corpus = tuple(
        replace(item, vector=(-1.0, 0.0)) if item.item_id == "rel-b" else item
        for item in case.corpus
    )
    report = evaluate_retrieval(replace(case, corpus=corpus))
    check = report.check(CheckKind.MODALITY)
    assert check is not None and check.verdict is RetrievalVerdict.FAIL
    metrics = dict(check.metrics)
    assert metrics["modality_recall_gap"] == 1.0
    assert metrics["cross_modal_recall_at_k"] == 0.0


def test_drift_measures_displacement_and_recall_drop() -> None:
    case = _case()
    rotated = tuple(
        replace(item, vector=(item.vector[1], item.vector[0]))
        if item.item_id in {"rel-a", "rel-b"}
        else item
        for item in case.corpus
    )
    report = evaluate_retrieval(replace(case, baseline_corpus=rotated))
    check = report.check(CheckKind.DRIFT)
    assert check is not None and check.verdict is RetrievalVerdict.FAIL
    assert dict(check.metrics)["embedding_drift"] > 0.2


def test_collapsed_corpus_fails() -> None:
    case = _case()
    corpus = tuple(
        replace(item, vector=(1.0, 0.01 * index))
        for index, item in enumerate(case.corpus)
    )
    report = evaluate_retrieval(replace(case, corpus=corpus))
    check = report.check(CheckKind.COLLAPSE)
    assert check is not None and check.verdict is RetrievalVerdict.FAIL


def test_paraphrase_instability_fails() -> None:
    case = _case()
    query = replace(case.queries[0], paraphrases=((-1.0, 0.0),))
    report = evaluate_retrieval(replace(case, queries=(query,)))
    check = report.check(CheckKind.PARAPHRASE_STABILITY)
    assert check is not None and check.verdict is RetrievalVerdict.FAIL


@pytest.mark.parametrize(
    "vector",
    [(0.0, 0.0), (math.nan, 1.0), (math.inf, 1.0), ()],
)
def test_degenerate_vectors_refused(vector: tuple[float, ...]) -> None:
    with pytest.raises((TypeError, ValueError)):
        CorpusItem("x", vector)


def test_contradictory_labels_refused() -> None:
    with pytest.raises(ValueError, match="both relevant and hard-negative"):
        QueryCase("q", (1.0, 0.0), ("a",), hard_negative_ids=("a",))


def test_empty_relevant_refused() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        QueryCase("q", (1.0, 0.0), ())


def test_unknown_and_duplicate_ids_refused() -> None:
    with pytest.raises(ValueError, match="unknown corpus"):
        _case(queries=(QueryCase("q", (1.0, 0.0), ("ghost",)),), grounding=())
    case = _case()
    with pytest.raises(ValueError, match="unique"):
        replace(case, corpus=case.corpus + (case.corpus[0],))


def test_dimension_mismatch_refused() -> None:
    case = _case()
    with pytest.raises(ValueError, match="one dimension"):
        replace(case, queries=(replace(case.queries[0], vector=(1.0, 0.0, 0.0)),))
    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine((1.0, 0.0), (1.0,))


def test_baseline_must_cover_exactly_corpus_ids() -> None:
    case = _case()
    with pytest.raises(ValueError, match="exactly the corpus ids"):
        replace(case, baseline_corpus=case.corpus[:2])


def test_policy_bounds_refused() -> None:
    with pytest.raises(ValueError):
        RetrievalPolicy(k=0)
    with pytest.raises(ValueError):
        RetrievalPolicy(min_recall_at_k=1.5)
    with pytest.raises(TypeError):
        RetrievalPolicy(k=True)  # type: ignore[arg-type]


def test_json_round_trip_and_strict_keys() -> None:
    payload = {
        "name": "json-case",
        "corpus": [
            {"id": "a", "vector": [1, 0], "modality": "text"},
            {"id": "b", "vector": [0, 1], "modality": "image"},
        ],
        "queries": [
            {
                "id": "q",
                "vector": [1, 0.1],
                "relevant_ids": ["a", "b"],
                "hard_negative_ids": [],
                "paraphrases": [[1, 0.2]],
            }
        ],
        "policy": {"k": 2},
    }
    case = retrieval_case_from_json(json.dumps(payload))
    assert case.policy.k == 2
    assert case.corpus[1].modality is Modality.IMAGE
    payload["surprise"] = True
    with pytest.raises(ValueError, match="unknown keys"):
        retrieval_case_from_json(json.dumps(payload))
    with pytest.raises(ValueError, match="invalid JSON"):
        retrieval_case_from_json("{nope")
    bad = json.loads(json.dumps(payload))
    del bad["surprise"]
    bad["corpus"][0]["modality"] = "smell"
    with pytest.raises(ValueError, match="must be one of"):
        retrieval_case_from_json(json.dumps(bad))


def test_example_case_passes_require_all() -> None:
    from pathlib import Path

    text = (
        Path(__file__).resolve().parents[1] / "examples" / "retrieval-case.json"
    ).read_text(encoding="utf-8")
    report = evaluate_retrieval(retrieval_case_from_json(text), require_all=True)
    assert report.verdict is RetrievalVerdict.PASS, report.summary()


def test_extreme_magnitude_vectors_do_not_overflow() -> None:
    # Finite components near 1e308 square to inf if unscaled; the
    # true cosine of these orthogonal vectors is 0.
    assert cosine((1e308, 1e308), (1e308, -1e308)) == pytest.approx(0.0)
    assert cosine((1e-308, 0.0), (1.0, 0.0)) == pytest.approx(1.0)
    item = CorpusItem("big", (1e308, 1e308))
    assert item.vector == (1.0, 1.0)


def test_attainability_normalization_many_relevant_small_k() -> None:
    # 20 relevant, K=5: raw recall caps at 0.25 through no fault of
    # the embeddings. Normalized recall must be 1.0 and PASS.
    corpus = tuple(
        CorpusItem(f"rel-{i}", (1.0, 0.01 * i)) for i in range(20)
    ) + (CorpusItem("noise", (-1.0, 0.0)),)
    case = RetrievalEvalCase(
        name="many-relevant",
        corpus=corpus,
        queries=(
            QueryCase("q", (1.0, 0.0), tuple(f"rel-{i}" for i in range(20))),
        ),
        policy=RetrievalPolicy(k=5),
    )
    report = evaluate_retrieval(case)
    assert report.queries[0].recall_at_k == pytest.approx(0.25)
    assert report.queries[0].normalized_recall_at_k == pytest.approx(1.0)
    ranking = report.check(CheckKind.RANKING)
    assert ranking is not None and ranking.verdict is RetrievalVerdict.PASS
    balance = report.check(CheckKind.RETRIEVAL_BALANCE)
    assert balance is not None and balance.verdict is RetrievalVerdict.PASS


def test_attainability_normalization_one_relevant_large_k() -> None:
    # 1 relevant, K=10: raw precision caps at 0.1; over-retrieval
    # must not false-fail.
    corpus = (CorpusItem("rel", (1.0, 0.0)),) + tuple(
        CorpusItem(f"noise-{i}", (0.0, 1.0)) for i in range(9)
    )
    case = RetrievalEvalCase(
        name="one-relevant",
        corpus=corpus,
        queries=(QueryCase("q", (1.0, 0.0), ("rel",)),),
        policy=RetrievalPolicy(k=10),
    )
    report = evaluate_retrieval(case)
    assert report.queries[0].precision_at_k == pytest.approx(0.1)
    assert report.queries[0].normalized_precision_at_k == pytest.approx(1.0)
    assert report.queries[0].balance is Balance.BALANCED


def test_mined_hard_negative_displacement_without_declaration() -> None:
    # Nobody declared the near-miss; mining must still surface it
    # displacing a relevant item from the top K.
    corpus = (
        CorpusItem("rel-a", (1.0, 0.0)),
        CorpusItem("rel-b", (0.8, 0.6)),
        CorpusItem("sneaky", (0.999, 0.01)),
    )
    case = RetrievalEvalCase(
        name="mined",
        corpus=corpus,
        queries=(QueryCase("q", (1.0, 0.0), ("rel-a", "rel-b")),),
        policy=RetrievalPolicy(k=2, max_mined_displacement_rate=0.0),
    )
    report = evaluate_retrieval(case)
    assert report.queries[0].mined_displacements == ("sneaky",)
    check = report.check(CheckKind.HARD_NEGATIVE)
    assert check is not None and check.verdict is RetrievalVerdict.FAIL
    assert dict(check.metrics)["mined_displacement_rate"] == 1.0


def test_grounding_delta_must_be_positive() -> None:
    case = _case(grounding=(GroundingPair("q1", True, True),))
    report = evaluate_retrieval(case)
    check = report.check(CheckKind.GROUNDING)
    assert check is not None and check.verdict is RetrievalVerdict.FAIL
    assert dict(check.metrics)["grounding_delta"] == 0.0
    with pytest.raises(ValueError, match="unknown query"):
        _case(grounding=(GroundingPair("ghost", True, False),))


def test_cross_modal_vacuous_is_unmeasured_not_perfect() -> None:
    # Relevant items span text and image, but each query only has
    # same-modality relevant items: cross-modal recall is unmeasured.
    corpus = (
        CorpusItem("text-rel", (1.0, 0.0), Modality.TEXT),
        CorpusItem("image-rel", (0.0, 1.0), Modality.IMAGE),
        CorpusItem("filler", (-1.0, 0.0), Modality.TEXT),
    )
    case = RetrievalEvalCase(
        name="no-cross",
        corpus=corpus,
        queries=(
            QueryCase("qt", (1.0, 0.0), ("text-rel",), modality=Modality.TEXT),
            QueryCase(
                "qi", (0.0, 1.0), ("image-rel",), modality=Modality.IMAGE
            ),
        ),
        policy=RetrievalPolicy(k=1),
    )
    strict = evaluate_retrieval(case, require_all=True)
    modality = strict.check(CheckKind.MODALITY)
    assert modality is not None
    assert modality.verdict is RetrievalVerdict.UNMEASURED
    assert "cross_modal_recall_at_k" not in dict(modality.metrics)


def test_min_queries_refuses_tiny_sample_gate() -> None:
    case = _case(policy=RetrievalPolicy(k=2, min_queries=10))
    report = evaluate_retrieval(case)
    ranking = report.check(CheckKind.RANKING)
    assert ranking is not None
    assert ranking.verdict is RetrievalVerdict.UNMEASURED
    assert report.verdict is RetrievalVerdict.UNMEASURED


def test_max_item_drift_gates_minority_damage() -> None:
    case = _case()
    baseline = tuple(
        replace(item, vector=(-1.0, 0.0)) if item.item_id == "far" else item
        for item in case.corpus
    )
    # far flips from (-1,0) baseline... current far is (-1,0) too, so
    # rotate the baseline copy of one item fully instead.
    baseline = tuple(
        replace(item, vector=(0.0, -1.0)) if item.item_id == "far" else item
        for item in case.corpus
    )
    report = evaluate_retrieval(
        replace(case, baseline_corpus=baseline)
    )
    drift = report.check(CheckKind.DRIFT)
    assert drift is not None
    metrics = dict(drift.metrics)
    assert metrics["max_item_drift"] > 0.5
    assert drift.verdict is RetrievalVerdict.FAIL


def test_no_declared_hard_negatives_unmeasured_no_fabricated_zeros() -> None:
    corpus = (CorpusItem("a", (1.0, 0.0)), CorpusItem("b", (0.0, 1.0)))
    case = RetrievalEvalCase(
        name="h",
        corpus=corpus,
        queries=(QueryCase("q", (1.0, 0.0), ("a",)),),
        policy=RetrievalPolicy(k=1),
    )
    check = evaluate_retrieval(case, require_all=True).check(CheckKind.HARD_NEGATIVE)
    assert check is not None and check.verdict is RetrievalVerdict.UNMEASURED
    metrics = dict(check.metrics)
    assert "hard_negative_margin" not in metrics
    assert "hard_negative_intrusion_rate" not in metrics
    assert metrics["mined_displacement_rate"] == 0.0


def test_partial_coverage_cannot_pass() -> None:
    # One grounding pair and one paraphrase on one of four queries is
    # a cherry-picked signal, not a measured gate.
    case = _case()
    queries = (case.queries[0],) + tuple(
        replace(case.queries[0], query_id=f"q{i}", paraphrases=(), hard_negative_ids=())
        for i in range(2, 5)
    )
    report = evaluate_retrieval(replace(case, queries=queries))
    for kind in (
        CheckKind.GROUNDING,
        CheckKind.PARAPHRASE_STABILITY,
        CheckKind.HARD_NEGATIVE,
    ):
        check = report.check(kind)
        assert check is not None and check.verdict is RetrievalVerdict.UNMEASURED, kind
    assert report.verdict is not RetrievalVerdict.PASS


def test_modality_attainability_k_below_relevant_count() -> None:
    # K=1 with relevant items in two modalities: a perfect ranking
    # cannot retrieve both, so modality must not false-FAIL.
    corpus = (
        CorpusItem("t", (1.0, 0.0), Modality.TEXT),
        CorpusItem("i", (0.9, 0.1), Modality.IMAGE),
        CorpusItem("n", (-1.0, 0.0), Modality.TEXT),
    )
    case = RetrievalEvalCase(
        name="y",
        corpus=corpus,
        queries=(QueryCase("q", (1.0, 0.0), ("t", "i")),),
        policy=RetrievalPolicy(k=1),
    )
    check = evaluate_retrieval(case).check(CheckKind.MODALITY)
    assert check is not None and check.verdict is RetrievalVerdict.UNMEASURED


def test_modality_failing_gap_not_downgraded_by_absent_cross_modal() -> None:
    corpus = (
        CorpusItem("text-rel", (1.0, 0.0), Modality.TEXT),
        CorpusItem("image-rel", (0.0, 1.0), Modality.IMAGE),
        CorpusItem("image-noise", (0.99, 0.01), Modality.IMAGE),
    )
    case = RetrievalEvalCase(
        name="gap",
        corpus=corpus,
        queries=(
            QueryCase("qt", (1.0, 0.0), ("text-rel",), modality=Modality.TEXT),
            QueryCase("qi", (1.0, 0.0), ("image-rel",), modality=Modality.IMAGE),
        ),
        policy=RetrievalPolicy(k=1),
    )
    check = evaluate_retrieval(case, require_all=True).check(CheckKind.MODALITY)
    assert check is not None and check.verdict is RetrievalVerdict.FAIL


def test_k_above_corpus_size_normalized_precision_bounded() -> None:
    corpus = (CorpusItem("rel", (1.0, 0.0)), CorpusItem("noise", (0.0, 1.0)))
    case = RetrievalEvalCase(
        name="big-k",
        corpus=corpus,
        queries=(QueryCase("q", (1.0, 0.0), ("rel",)),),
        policy=RetrievalPolicy(k=10),
    )
    report = evaluate_retrieval(case)
    assert report.queries[0].normalized_precision_at_k == pytest.approx(1.0)
    balance = report.check(CheckKind.RETRIEVAL_BALANCE)
    assert balance is not None
    assert dict(balance.metrics)["over_retrieval_rate"] >= 0.0
    assert dict(balance.metrics)["raw_over_retrieval_rate"] == pytest.approx(0.5)


def test_public_cosine_rejects_non_finite() -> None:
    with pytest.raises(ValueError):
        cosine((math.nan, 0.0), (1.0, 0.0))
    with pytest.raises(ValueError):
        cosine((math.inf, 0.0), (1.0, 0.0))
    with pytest.raises((TypeError, ValueError)):
        rank_items((math.nan, 0.0), (CorpusItem("a", (1.0, 0.0)),))


def test_huge_json_integer_refused_as_value_error() -> None:
    payload = {
        "name": "huge",
        "corpus": [{"id": "a", "vector": [10**400, 0]}],
        "queries": [{"id": "q", "vector": [1, 0], "relevant_ids": ["a"]}],
    }
    with pytest.raises(ValueError):
        retrieval_case_from_json(json.dumps(payload))


def test_bimodal_collapse_fails() -> None:
    corpus = tuple(
        CorpusItem(f"p{i}", (1.0, 0.0)) for i in range(10)
    ) + tuple(CorpusItem(f"m{i}", (-1.0, 0.0)) for i in range(10))
    case = RetrievalEvalCase(
        name="bimodal",
        corpus=corpus,
        queries=(QueryCase("q", (1.0, 0.0), ("p0",)),),
        policy=RetrievalPolicy(k=1),
    )
    check = evaluate_retrieval(case).check(CheckKind.COLLAPSE)
    assert check is not None and check.verdict is RetrievalVerdict.FAIL
    assert dict(check.metrics)["mean_abs_pairwise_cosine"] > 0.95


def test_balance_check_present_when_ranking_unmeasured() -> None:
    case = _case(policy=RetrievalPolicy(k=2, min_queries=10))
    report = evaluate_retrieval(case)
    balance = report.check(CheckKind.RETRIEVAL_BALANCE)
    assert balance is not None and balance.verdict is RetrievalVerdict.UNMEASURED


def test_huge_integer_policy_fields_refused() -> None:
    with pytest.raises(ValueError):
        RetrievalPolicy(k=10**400)
    payload = {
        "name": "huge-k",
        "corpus": [{"id": "a", "vector": [1, 0]}],
        "queries": [{"id": "q", "vector": [1, 0], "relevant_ids": ["a"]}],
        "policy": {"k": 10**400},
    }
    with pytest.raises(ValueError):
        retrieval_case_from_json(json.dumps(payload))
    with pytest.raises(ValueError):
        RetrievalPolicy(collapse_max_items=1)


def test_per_modality_bimodal_collapse_fails() -> None:
    # Diverse text dilutes the global mean; the image modality sits
    # on one line split between opposed clusters.
    text = tuple(
        CorpusItem(f"t{i}", (math.cos(i), math.sin(i), 0.0), Modality.TEXT)
        for i in range(30)
    )
    image = tuple(
        CorpusItem(f"ip{i}", (1.0, 0.0, 0.0), Modality.IMAGE) for i in range(5)
    ) + tuple(
        CorpusItem(f"im{i}", (-1.0, 0.0, 0.0), Modality.IMAGE) for i in range(5)
    )
    case = RetrievalEvalCase(
        name="modality-collapse",
        corpus=text + image,
        queries=(QueryCase("q", (1.0, 0.0, 0.0), ("t0",)),),
        policy=RetrievalPolicy(k=1),
    )
    check = evaluate_retrieval(case).check(CheckKind.COLLAPSE)
    assert check is not None and check.verdict is RetrievalVerdict.FAIL
    assert dict(check.metrics)["worst_modality_abs_pairwise_cosine"] > 0.95


def test_report_contract_rejects_fabricated_pass() -> None:
    from agenteval_bench.retrieval_eval import RetrievalCheck, RetrievalReport

    unmeasured = RetrievalCheck(
        CheckKind.DRIFT, RetrievalVerdict.UNMEASURED, "absent"
    )
    with pytest.raises(ValueError, match="missing check kinds"):
        RetrievalReport(
            name="fake",
            verdict=RetrievalVerdict.PASS,
            checks=(unmeasured,),
            queries=(),
            absent_checks=(CheckKind.DRIFT,),
        )
    with pytest.raises(TypeError):
        RetrievalCheck(
            CheckKind.DRIFT,
            RetrievalVerdict.PASS,
            "x",
            [("embedding_drift", 0.1)],  # type: ignore[arg-type]
        )
    # absent_checks is canonical: every UNMEASURED kind is listed,
    # whichever branch produced it.
    report = evaluate_retrieval(RetrievalEvalCase(name="e", corpus=(), queries=()))
    unmeasured_kinds = {
        entry.kind
        for entry in report.checks
        if entry.verdict is RetrievalVerdict.UNMEASURED
    }
    assert set(report.absent_checks) == unmeasured_kinds


def test_report_rejects_pass_by_omission() -> None:
    from agenteval_bench.retrieval_eval import RetrievalCheck, RetrievalReport

    only_ranking = RetrievalCheck(CheckKind.RANKING, RetrievalVerdict.PASS, "ok")
    with pytest.raises(ValueError, match="missing check kinds"):
        RetrievalReport(
            name="fake",
            verdict=RetrievalVerdict.PASS,
            checks=(only_ranking,),
            queries=(),
            absent_checks=(),
        )
    report = evaluate_retrieval(_case(), require_all=True)
    with pytest.raises(ValueError, match="absent_checks must equal"):
        replace(report, absent_checks=(CheckKind.DRIFT,))
    with pytest.raises(TypeError):
        replace(report, absent_checks=("drift",))  # type: ignore[arg-type]


def test_deeply_nested_json_refused_as_value_error() -> None:
    with pytest.raises(ValueError, match="nesting too deep"):
        retrieval_case_from_json("[" * 20000 + "]" * 20000)
