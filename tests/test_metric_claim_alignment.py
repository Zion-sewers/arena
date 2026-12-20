"""Adversarial tests for the metric-claim alignment gate (arena#88).

Each named failure mode from the issue is constructed and must fail
by its typed kind; the honest scorecards (graded ranking with nDCG,
binary ranking with mAP, known-item MRR, coverage with three-k
recall) must pass. Values in fixtures are recomputed through the
module under test only where the test is about alignment, never
where it is about the metric math itself: the math tests pin
hand-computed numbers.
"""

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.metric_claim_alignment import (
    AlignmentError,
    Claim,
    FindingKind,
    MetricName,
    Query,
    RelevanceKind,
    ReportedMetric,
    Scorecard,
    Verdict,
    audit_scorecard,
    case_from_json,
    compute_metric,
)


def kinds(report):
    return {f.kind for f in report.findings}


def graded_queries():
    return (
        Query("q1", (3.0, 0.0, 2.0, 1.0, 0.0), 4, (3.0, 2.0, 2.0, 1.0, 0.0, 0.0)),
        Query("q2", (0.0, 2.0, 3.0, 0.0, 1.0), 3, (3.0, 2.0, 1.0, 0.0, 0.0)),
        Query("q3", (1.0, 3.0, 0.0, 2.0, 0.0), 3, (3.0, 2.0, 1.0, 0.0, 0.0, 0.0)),
    )


def binary_queries():
    return (
        Query("q1", (1.0, 0.0, 1.0, 1.0, 0.0), 4),
        Query("q2", (0.0, 1.0, 1.0, 0.0, 1.0), 3),
    )


def honest(queries, specs):
    return tuple(
        ReportedMetric(
            name=name,
            claim=claim,
            value=compute_metric(name, queries, k),
            k=k,
        )
        for name, claim, k in specs
    )


def graded_ranking_card(metrics=None, **overrides):
    queries = graded_queries()
    if metrics is None:
        metrics = honest(
            queries,
            [(MetricName.NDCG, Claim.RANKING, k) for k in (1, 3, 5)],
        )
    fields = {
        "name": "graded-ranking",
        "task_claim": Claim.RANKING,
        "relevance_kind": RelevanceKind.GRADED,
        "multi_relevant": True,
        "queries": queries,
        "metrics": metrics,
    }
    fields.update(overrides)
    return Scorecard(**fields)


# --- metric math, hand-computed -------------------------------------


def test_mrr_hand_computed():
    queries = (Query("a", (0.0, 1.0), 1), Query("b", (1.0, 0.0), 1))
    assert compute_metric(MetricName.MRR, queries) == pytest.approx(0.75)


def test_map_hand_computed():
    # AP: hits at ranks 1 and 3 -> (1/1 + 2/3) / 2 relevant.
    queries = (Query("a", (1.0, 0.0, 1.0), 2),)
    assert compute_metric(MetricName.MAP, queries) == pytest.approx(
        (1.0 + 2.0 / 3.0) / 2.0
    )


def test_ndcg_hand_computed():
    queries = (Query("a", (1.0, 3.0), 2, (3.0, 1.0)),)
    dcg = (2**1 - 1) / math.log2(2) + (2**3 - 1) / math.log2(3)
    idcg = (2**3 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
    assert compute_metric(MetricName.NDCG, queries, 2) == pytest.approx(
        dcg / idcg
    )


def test_recall_denominator_is_pool_not_retrieved():
    queries = (Query("a", (1.0, 1.0), 10),)
    assert compute_metric(MetricName.RECALL, queries, 2) == pytest.approx(0.2)


def test_ndcg_without_pool_refused():
    with pytest.raises(AlignmentError):
        compute_metric(MetricName.NDCG, binary_queries(), 3)


# --- honest scorecards pass ------------------------------------------


def test_graded_ranking_with_ndcg_three_k_passes():
    report = audit_scorecard(graded_ranking_card())
    assert report.verdict is Verdict.PASS, report.findings


def test_binary_ranking_with_map_passes():
    queries = binary_queries()
    card = Scorecard(
        name="binary-ranking",
        task_claim=Claim.RANKING,
        relevance_kind=RelevanceKind.BINARY,
        multi_relevant=True,
        queries=queries,
        metrics=honest(queries, [(MetricName.MAP, Claim.RANKING, None)]),
    )
    assert audit_scorecard(card).verdict is Verdict.PASS


def test_known_item_mrr_passes():
    queries = (Query("a", (0.0, 1.0, 0.0), 1), Query("b", (1.0, 0.0), 1))
    card = Scorecard(
        name="known-item",
        task_claim=Claim.FIRST_RELEVANT,
        relevance_kind=RelevanceKind.BINARY,
        multi_relevant=False,
        queries=queries,
        metrics=honest(
            queries, [(MetricName.MRR, Claim.FIRST_RELEVANT, None)]
        ),
    )
    assert audit_scorecard(card).verdict is Verdict.PASS


def test_coverage_with_three_k_recall_passes():
    queries = binary_queries()
    card = Scorecard(
        name="coverage",
        task_claim=Claim.COVERAGE,
        relevance_kind=RelevanceKind.BINARY,
        multi_relevant=True,
        queries=queries,
        metrics=honest(
            queries, [(MetricName.RECALL, Claim.COVERAGE, k) for k in (1, 3, 5)]
        ),
    )
    assert audit_scorecard(card).verdict is Verdict.PASS


def test_mrr_beside_ndcg_on_multi_relevant_is_not_mrr_only():
    queries = graded_queries()
    metrics = honest(
        queries,
        [(MetricName.MRR, Claim.FIRST_RELEVANT, None)]
        + [(MetricName.NDCG, Claim.RANKING, k) for k in (1, 3, 5)],
    )
    report = audit_scorecard(graded_ranking_card(metrics=metrics))
    assert report.verdict is Verdict.PASS, report.findings


# --- the issue's three named failures --------------------------------


def test_mrr_only_on_multi_relevant_fails():
    queries = graded_queries()
    metrics = honest(queries, [(MetricName.MRR, Claim.FIRST_RELEVANT, None)])
    report = audit_scorecard(graded_ranking_card(metrics=metrics))
    assert report.verdict is Verdict.FAIL
    assert FindingKind.MRR_ONLY_ON_MULTI_RELEVANT in kinds(report)
    assert FindingKind.RANKING_CLAIM_WITHOUT_RANKING_METRIC in kinds(report)


def test_map_on_graded_fails():
    queries = graded_queries()
    metrics = honest(queries, [(MetricName.MAP, Claim.RANKING, None)])
    report = audit_scorecard(graded_ranking_card(metrics=metrics))
    assert report.verdict is Verdict.FAIL
    assert FindingKind.MAP_ON_GRADED in kinds(report)


def test_single_k_recall_fails():
    queries = binary_queries()
    metrics = honest(queries, [(MetricName.RECALL, Claim.COVERAGE, 10)])
    card = Scorecard(
        name="coverage",
        task_claim=Claim.COVERAGE,
        relevance_kind=RelevanceKind.BINARY,
        multi_relevant=True,
        queries=queries,
        metrics=metrics,
    )
    report = audit_scorecard(card)
    assert report.verdict is Verdict.FAIL
    assert FindingKind.K_SENSITIVITY_UNDISCLOSED in kinds(report)


def test_precision_only_ranking_claim_fails():
    queries = graded_queries()
    metrics = honest(
        queries, [(MetricName.PRECISION, Claim.COVERAGE, k) for k in (1, 3, 5)]
    )
    report = audit_scorecard(graded_ranking_card(metrics=metrics))
    assert report.verdict is Verdict.FAIL
    assert FindingKind.RANKING_CLAIM_WITHOUT_RANKING_METRIC in kinds(report)


# --- declarations are not trusted ------------------------------------


def test_declared_binary_with_graded_scores_fails():
    report = audit_scorecard(
        graded_ranking_card(relevance_kind=RelevanceKind.BINARY)
    )
    assert FindingKind.RELEVANCE_KIND_MISMATCH in kinds(report)


def test_declared_single_relevant_with_multi_counts_fails():
    report = audit_scorecard(graded_ranking_card(multi_relevant=False))
    assert FindingKind.MULTI_RELEVANT_MISMATCH in kinds(report)


def test_inflated_value_fails_recomputation():
    queries = graded_queries()
    metrics = list(
        honest(queries, [(MetricName.NDCG, Claim.RANKING, k) for k in (1, 3, 5)])
    )
    metrics[1] = ReportedMetric(
        name=MetricName.NDCG,
        claim=Claim.RANKING,
        value=min(1.0, metrics[1].value + 0.05),
        k=3,
    )
    report = audit_scorecard(graded_ranking_card(metrics=tuple(metrics)))
    assert FindingKind.VALUE_MISMATCH in kinds(report)


def test_metric_declaring_wrong_claim_fails():
    queries = graded_queries()
    metrics = honest(
        queries, [(MetricName.NDCG, Claim.COVERAGE, k) for k in (1, 3, 5)]
    )
    report = audit_scorecard(graded_ranking_card(metrics=metrics))
    assert FindingKind.METRIC_CLAIM_MISMATCH in kinds(report)


def test_vacuous_k_disclosure_fails():
    queries = graded_queries()  # longest ranking is 5
    metrics = honest(
        queries, [(MetricName.NDCG, Claim.RANKING, k) for k in (5, 10, 20)]
    )
    report = audit_scorecard(graded_ranking_card(metrics=metrics))
    assert FindingKind.K_SENSITIVITY_VACUOUS in kinds(report)


def test_duplicate_metric_fails():
    queries = graded_queries()
    metrics = honest(
        queries,
        [(MetricName.NDCG, Claim.RANKING, k) for k in (1, 3, 5, 5)],
    )
    report = audit_scorecard(graded_ranking_card(metrics=metrics))
    assert FindingKind.DUPLICATE_METRIC in kinds(report)


def test_no_relevant_items_is_unknown_not_pass():
    queries = (Query("a", (0.0, 0.0), 0),)
    card = Scorecard(
        name="empty",
        task_claim=Claim.COVERAGE,
        relevance_kind=RelevanceKind.BINARY,
        multi_relevant=False,
        queries=queries,
        metrics=(
            ReportedMetric(MetricName.RECALL, Claim.COVERAGE, 0.0, k=1),
            ReportedMetric(MetricName.RECALL, Claim.COVERAGE, 0.0, k=2),
            ReportedMetric(MetricName.RECALL, Claim.COVERAGE, 0.0, k=3),
        ),
    )
    report = audit_scorecard(card)
    assert report.verdict is Verdict.UNKNOWN
    assert FindingKind.NO_RELEVANT_ITEMS in kinds(report)


# --- boundary parsing -------------------------------------------------


def test_query_rejects_shrunk_denominator():
    with pytest.raises(AlignmentError):
        Query("a", (1.0, 1.0), 1)


def test_query_rejects_ranked_grade_outside_pool():
    with pytest.raises(AlignmentError):
        Query("a", (3.0,), 1, (1.0, 0.0))


def test_at_k_metric_without_k_rejected():
    with pytest.raises(AlignmentError):
        ReportedMetric(MetricName.RECALL, Claim.COVERAGE, 0.5)


def test_mrr_with_k_rejected():
    with pytest.raises(AlignmentError):
        ReportedMetric(MetricName.MRR, Claim.FIRST_RELEVANT, 0.5, k=5)


def test_json_round_trip_and_strict_keys():
    text = """
    {"name": "x", "task_claim": "ranking", "relevance_kind": "binary",
     "multi_relevant": true,
     "queries": [{"query_id": "q1", "ranked_grades": [1, 0, 1],
                  "total_relevant": 2}],
     "metrics": [{"name": "map", "claim": "ranking", "value": 0.833333}]}
    """
    card = case_from_json(text)
    assert audit_scorecard(card).verdict is Verdict.PASS
    with pytest.raises(AlignmentError):
        case_from_json(text.replace('"name": "x"', '"name": "x", "extra": 1'))
    with pytest.raises(AlignmentError):
        case_from_json(text.replace('"multi_relevant": true', '"multi_relevant": 1'))


# --- properties --------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(
    grades=st.lists(
        st.sampled_from([0.0, 1.0, 2.0, 3.0]), min_size=2, max_size=12
    )
)
def test_recall_is_monotone_in_k(grades):
    total = sum(1 for g in grades if g > 0)
    if total == 0:
        return
    queries = (Query("q", tuple(grades), total),)
    values = [
        compute_metric(MetricName.RECALL, queries, k)
        for k in range(1, len(grades) + 1)
    ]
    assert values == sorted(values)


@settings(max_examples=60, deadline=None)
@given(
    grades=st.lists(
        st.sampled_from([0.0, 1.0, 2.0, 3.0]), min_size=2, max_size=12
    )
)
def test_ideal_ranking_scores_ndcg_one(grades):
    total = sum(1 for g in grades if g > 0)
    if total == 0:
        return
    ideal = tuple(sorted(grades, reverse=True))
    queries = (Query("q", ideal, total, tuple(grades)),)
    assert compute_metric(
        MetricName.NDCG, queries, len(grades)
    ) == pytest.approx(1.0)


def test_precision_counts_zero_relevant_queries():
    # Hand-computed: q1 precision@2 = 1/2, q2 (no relevant) = 0/2.
    # Dropping q2 would inflate the mean to 0.5; honest mean 0.25.
    queries = (Query("q1", (1.0, 0.0), 1), Query("q2", (0.0, 0.0), 0))
    assert compute_metric(MetricName.PRECISION, queries, 2) == pytest.approx(0.25)


def test_zero_relevant_query_with_recall_fails_not_silent():
    queries = (Query("q1", (1.0, 0.0, 1.0), 2), Query("q2", (0.0, 0.0), 0))
    metrics = honest(
        queries, [(MetricName.RECALL, Claim.COVERAGE, k) for k in (1, 2, 3)]
    )
    card = Scorecard(
        name="mixed",
        task_claim=Claim.COVERAGE,
        relevance_kind=RelevanceKind.BINARY,
        multi_relevant=True,
        queries=queries,
        metrics=metrics,
    )
    report = audit_scorecard(card)
    assert report.verdict is Verdict.FAIL
    assert FindingKind.ZERO_RELEVANT_QUERIES_EXCLUDED in kinds(report)


def test_absurd_grade_refused_at_boundary():
    with pytest.raises(AlignmentError):
        Query("q", (1e9,), 1)


def test_cli_json_out_stdout_is_pure_json(tmp_path, capsys):
    # Regression: --json --out must not print "Report: <path>" to
    # stdout, which would corrupt the JSON a caller pipes to a parser.
    import json

    from agenteval_bench.cli import cmd_metric_claim_alignment

    case = {
        "name": "known-item",
        "task_claim": "first-relevant",
        "relevance_kind": "binary",
        "multi_relevant": False,
        "queries": [
            {
                "query_id": "q1",
                "ranked_grades": [1, 0],
                "total_relevant": 1,
            }
        ],
        "metrics": [
            {"name": "mrr", "claim": "first-relevant", "value": 1.0}
        ],
    }
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(case), encoding="utf-8")
    out_path = tmp_path / "report.json"
    code = cmd_metric_claim_alignment(
        ["--case", str(case_path), "--json", "--out", str(out_path)]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "metric-claim-alignment"
    assert json.loads(out_path.read_text(encoding="utf-8")) == payload
