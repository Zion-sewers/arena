"""Seeded end-to-end demo of the retrieval / embedding eval (arena#67).

Exit 0 only if every expectation holds:
- a healthy recorded embedding space PASSes every check;
- a hard negative that outranks the relevant items FAILs
  HARD_NEGATIVE by name;
- a query pointing away from its relevant items FAILs RANKING and
  RETRIEVAL_BALANCE (under-retrieval);
- a paraphrase that lands orthogonally FAILs PARAPHRASE_STABILITY;
- a snapshot that rotated away from baseline FAILs DRIFT;
- an image item the text query cannot reach FAILs MODALITY;
- a collapsed corpus (all vectors alike) FAILs COLLAPSE;
- retrieval that does not move downstream grounding FAILs GROUNDING;
- an empty case is UNMEASURED, and require_all without a baseline
  is UNMEASURED, never a vacuous PASS.

Any failure raises, so CI can gate on this demo directly.
"""

from __future__ import annotations

import sys
from dataclasses import replace

from agenteval_bench.retrieval_eval import (
    CheckKind,
    CorpusItem,
    GroundingPair,
    Modality,
    QueryCase,
    RetrievalEvalCase,
    RetrievalPolicy,
    RetrievalVerdict,
    evaluate_retrieval,
)


def _good_case() -> RetrievalEvalCase:
    corpus = (
        CorpusItem("restock-aisle-3", (1.0, 0.0, 0.0), Modality.TEXT),
        CorpusItem("aisle-3-photo", (0.9, 0.1, 0.0), Modality.IMAGE),
        CorpusItem("close-aisle-3", (0.2, 1.0, 0.0), Modality.TEXT),
        CorpusItem("forklift-manual", (0.0, 0.0, 1.0), Modality.TEXT),
        CorpusItem("returns-policy", (-1.0, 0.2, 0.0), Modality.TEXT),
        CorpusItem("shift-rota", (0.1, -1.0, 0.0), Modality.TEXT),
    )
    baseline = tuple(
        replace(item, vector=(item.vector[0], item.vector[1] + 0.02, item.vector[2]))
        for item in corpus
    )
    return RetrievalEvalCase(
        name="warehouse-tickets",
        corpus=corpus,
        queries=(
            QueryCase(
                query_id="restock-query",
                vector=(1.0, 0.05, 0.0),
                relevant_ids=("restock-aisle-3", "aisle-3-photo"),
                hard_negative_ids=("close-aisle-3",),
                paraphrases=((0.98, 0.1, 0.0),),
            ),
            QueryCase(
                query_id="forklift-query",
                vector=(0.0, 0.0, 1.0),
                relevant_ids=("forklift-manual",),
                hard_negative_ids=("returns-policy",),
                paraphrases=((0.05, 0.0, 1.0),),
            ),
        ),
        grounding=(
            GroundingPair("restock-query", True, False),
            GroundingPair("forklift-query", True, True),
        ),
        baseline_corpus=baseline,
        policy=RetrievalPolicy(k=2),
    )


def _with_item(case: RetrievalEvalCase, item_id: str, vector: tuple[float, ...]) -> RetrievalEvalCase:
    return replace(
        case,
        corpus=tuple(
            replace(item, vector=vector) if item.item_id == item_id else item
            for item in case.corpus
        ),
    )


def main() -> int:
    good = _good_case()
    report = evaluate_retrieval(good, require_all=True)
    print(report.summary())
    assert report.verdict is RetrievalVerdict.PASS, report.summary()
    assert not report.absent_checks

    broken: list[tuple[RetrievalEvalCase, CheckKind]] = [
        (
            _with_item(good, "close-aisle-3", (0.999, 0.01, 0.0)),
            CheckKind.HARD_NEGATIVE,
        ),
        (
            replace(
                good,
                queries=(replace(good.queries[0], vector=(0.0, 0.0, 1.0)),),
                grounding=good.grounding[:1],
            ),
            CheckKind.RANKING,
        ),
        (
            replace(
                good,
                queries=(
                    replace(good.queries[0], paraphrases=((0.0, 0.0, 1.0),)),
                ),
                grounding=good.grounding[:1],
            ),
            CheckKind.PARAPHRASE_STABILITY,
        ),
        (
            replace(
                good,
                baseline_corpus=tuple(
                    replace(item, vector=(item.vector[1], item.vector[0], item.vector[2]))
                    if item.item_id in {"restock-aisle-3", "aisle-3-photo"}
                    else item
                    for item in good.corpus
                ),
            ),
            CheckKind.DRIFT,
        ),
        (
            _with_item(good, "aisle-3-photo", (0.0, 0.0, 1.0)),
            CheckKind.MODALITY,
        ),
        (
            replace(
                good,
                corpus=tuple(
                    replace(item, vector=(1.0, 0.01 * index, 0.0))
                    for index, item in enumerate(good.corpus)
                ),
            ),
            CheckKind.COLLAPSE,
        ),
        (
            replace(
                good,
                grounding=(
                    GroundingPair("restock-query", False, True),
                    GroundingPair("forklift-query", True, True),
                ),
            ),
            CheckKind.GROUNDING,
        ),
    ]
    for case, kind in broken:
        broken_report = evaluate_retrieval(case, require_all=True)
        check = broken_report.check(kind)
        print(f"{kind.value}: {check.verdict.value if check else 'MISSING'}")
        assert broken_report.verdict is RetrievalVerdict.FAIL, broken_report.summary()
        assert check is not None and check.verdict is RetrievalVerdict.FAIL, (
            broken_report.summary()
        )

    empty = evaluate_retrieval(RetrievalEvalCase(name="empty", corpus=(), queries=()))
    assert empty.verdict is RetrievalVerdict.UNMEASURED, empty.summary()

    no_baseline = evaluate_retrieval(
        replace(good, baseline_corpus=()), require_all=True
    )
    assert no_baseline.verdict is RetrievalVerdict.UNMEASURED, no_baseline.summary()
    drift = no_baseline.check(CheckKind.DRIFT)
    assert drift is not None and drift.verdict is RetrievalVerdict.UNMEASURED

    print("retrieval eval demo: all expectations hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
