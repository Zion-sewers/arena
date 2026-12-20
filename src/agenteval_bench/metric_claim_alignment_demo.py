"""Demo: metric-claim alignment gate (arena#88).

Four scorecards over the same graded multi-relevant task: the honest
one (nDCG at three ks) passes; MRR-only, mAP-on-graded, and a
single cherry-picked recall@k each fail by their typed kind. A
known-item MRR card passes too: the gate enforces match, not one
metric everywhere. Synthetic fixture, disclosed as such; it proves
the gate mechanics, not any real benchmark's quality.
"""

from __future__ import annotations

from agenteval_bench.metric_claim_alignment import (
    Claim,
    MetricName,
    Query,
    RelevanceKind,
    ReportedMetric,
    Scorecard,
    Verdict,
    audit_scorecard,
    compute_metric,
    render_summary,
)


def _honest(
    queries: tuple[Query, ...],
    specs: list[tuple[MetricName, Claim, int | None]],
) -> tuple[ReportedMetric, ...]:
    return tuple(
        ReportedMetric(
            name=name,
            claim=claim,
            value=compute_metric(name, queries, k),
            k=k,
        )
        for name, claim, k in specs
    )


def main() -> int:
    graded = (
        Query("q1", (3.0, 0.0, 2.0, 1.0, 0.0), 4, (3.0, 2.0, 2.0, 1.0, 0.0, 0.0)),
        Query("q2", (0.0, 2.0, 3.0, 0.0, 1.0), 3, (3.0, 2.0, 1.0, 0.0, 0.0)),
        Query("q3", (1.0, 3.0, 0.0, 2.0, 0.0), 3, (3.0, 2.0, 1.0, 0.0, 0.0, 0.0)),
    )

    def card(
        name: str,
        metrics: tuple[ReportedMetric, ...],
        claim: Claim = Claim.RANKING,
        queries: tuple[Query, ...] = graded,
        kind: RelevanceKind = RelevanceKind.GRADED,
        multi: bool = True,
    ) -> Scorecard:
        return Scorecard(
            name=name,
            task_claim=claim,
            relevance_kind=kind,
            multi_relevant=multi,
            queries=queries,
            metrics=metrics,
        )

    cases = [
        (
            "honest graded ranking (nDCG at k=1,3,5)",
            card(
                "honest",
                _honest(
                    graded,
                    [(MetricName.NDCG, Claim.RANKING, k) for k in (1, 3, 5)],
                ),
            ),
            Verdict.PASS,
        ),
        (
            "MRR-only on a multi-relevant task",
            card(
                "mrr-only",
                _honest(graded, [(MetricName.MRR, Claim.FIRST_RELEVANT, None)]),
            ),
            Verdict.FAIL,
        ),
        (
            "mAP on graded relevance",
            card(
                "map-on-graded",
                _honest(graded, [(MetricName.MAP, Claim.RANKING, None)]),
            ),
            Verdict.FAIL,
        ),
        (
            "single cherry-picked recall@5 for a ranking claim",
            card(
                "single-k",
                _honest(graded, [(MetricName.RECALL, Claim.COVERAGE, 5)]),
            ),
            Verdict.FAIL,
        ),
        (
            "known-item MRR (single-relevant) stays legal",
            card(
                "known-item",
                _honest(
                    (Query("a", (0.0, 1.0, 0.0), 1), Query("b", (1.0, 0.0), 1)),
                    [(MetricName.MRR, Claim.FIRST_RELEVANT, None)],
                ),
                claim=Claim.FIRST_RELEVANT,
                queries=(Query("a", (0.0, 1.0, 0.0), 1), Query("b", (1.0, 0.0), 1)),
                kind=RelevanceKind.BINARY,
                multi=False,
            ),
            Verdict.PASS,
        ),
    ]
    ok = True
    for label, scorecard, expected in cases:
        report = audit_scorecard(scorecard)
        status = "ok" if report.verdict is expected else "MISMATCH"
        if report.verdict is not expected:
            ok = False
        print(f"[{status}] {label}: expected {expected.value}")
        print(render_summary(report))
    print("demo verdict:", "pass" if ok else "fail")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
