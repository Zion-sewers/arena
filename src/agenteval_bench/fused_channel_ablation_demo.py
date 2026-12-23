"""Seeded end-to-end demo of the fused-channel ablation eval (arena#89).

Exit 0 only if every expectation holds:
- a healthy two-channel fusion (visual finds one relevant group,
  text finds the other) PASSes, each channel marginal above epsilon;
- the healthy suite with its text channel zeroed FAILs by name
  while the fused nDCG stays deceptively high, which is the
  blindness claim made executable: the aggregate dips slightly,
  the ablation names the dead channel;
- identical twin channels FAIL as redundant, not dead, because the
  solo score separates covering-for-each-other from contributing
  nothing;
- a harmful text channel FAILs as harmful, because ablating it
  improves the fused score;
- a healthy suite below the query minimum is UNKNOWN, never a
  thin-evidence pass.

The suites are synthetic and labeled as such: they prove gate
mechanics, not any real retrieval system's quality. Any failure
raises, so CI can gate on this demo directly.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from agenteval_bench.fused_channel_ablation import (
    Channel,
    ChannelStatus,
    Item,
    Query,
    Suite,
    Verdict,
    audit_suite,
    render_summary,
)


def _query(
    index: int,
    grades: Sequence[float],
    visual: Sequence[float],
    text: Sequence[float],
) -> Query:
    items = tuple(
        Item(
            item_id=f"q{index}-item{j}",
            grade=float(grades[j]),
            scores=(("visual", float(visual[j])), ("text", float(text[j]))),
        )
        for j in range(len(grades))
    )
    return Query(query_id=f"q{index}", items=items)


def healthy_suite(query_count: int = 24) -> Suite:
    """Visual finds items 0-2, text finds items 3-5, 6-7 distract."""
    queries: list[Query] = []
    for i in range(query_count):
        grades = [3 - (i % 2), 2, 1 + (i % 2), 2 + (i % 2), 3 - (i % 3 == 2), 1, 0, 0]
        visual = [10, 9, 8, 0, 0, 0, 3 + (i % 3), 2]
        text = [0, 0, 0, 10, 9, 8, 2, 3 + (i % 2)]
        order = list(range(8))
        order = order[i % 8 :] + order[: i % 8]
        items = tuple(
            Item(
                item_id=f"q{i}-item{j}",
                grade=float(grades[j]),
                scores=(
                    (
                        "visual",
                        visual[j] + (((i * 7 + j * 3) % 5) * 0.1 if visual[j] else 0.0),
                    ),
                    (
                        "text",
                        text[j] + (((i * 5 + j * 2) % 5) * 0.1 if text[j] else 0.0),
                    ),
                ),
            )
            for j in order
        )
        queries.append(Query(query_id=f"q{i}", items=items))
    return Suite(
        suite_id="synthetic-healthy",
        channels=(Channel("visual", 0.5), Channel("text", 0.5)),
        queries=tuple(queries),
    )


def _fixed_suite(
    suite_id: str, visual: Sequence[float], text: Sequence[float]
) -> Suite:
    grades = [3, 2, 1, 0, 0, 0]
    queries = []
    for i in range(24):
        # Small per-query jitter on non-zero scores keeps the 24
        # queries distinct evidence without changing any ranking.
        jittered_visual = [
            score + (i * 0.001 * (j + 1) if score else 0.0)
            for j, score in enumerate(visual)
        ]
        jittered_text = [
            score + (i * 0.0013 * (j + 1) if score else 0.0)
            for j, score in enumerate(text)
        ]
        queries.append(_query(i, grades, jittered_visual, jittered_text))
    return Suite(
        suite_id=suite_id,
        channels=(Channel("visual", 0.5), Channel("text", 0.5)),
        queries=tuple(queries),
    )


def main() -> int:
    healthy = audit_suite(healthy_suite())
    print(render_summary(healthy))
    assert healthy.verdict is Verdict.PASS, render_summary(healthy)
    assert all(
        channel.status is ChannelStatus.LIVE for channel in healthy.channels
    ), render_summary(healthy)

    healthy_case = healthy_suite()
    dead_queries = tuple(
        Query(
            query_id=query.query_id,
            items=tuple(
                Item(
                    item_id=item.item_id,
                    grade=item.grade,
                    scores=tuple(
                        (name, 0.0 if name == "text" else score)
                        for name, score in item.scores
                    ),
                )
                for item in query.items
            ),
        )
        for query in healthy_case.queries
    )
    dead = audit_suite(
        Suite(
            suite_id="synthetic-dead-text",
            channels=healthy_case.channels,
            queries=dead_queries,
        )
    )
    print(render_summary(dead))
    assert dead.verdict is Verdict.FAIL, render_summary(dead)
    assert dead.channel("text").status is ChannelStatus.DEAD, render_summary(dead)
    assert dead.channel("text").marginal == 0.0, render_summary(dead)
    assert dead.channel("visual").status is ChannelStatus.LIVE, render_summary(dead)
    # The blindness claim: same queries, same relevant items, text
    # killed. The aggregate only dips from the healthy fused score
    # and stays deceptively high, while half the system is off.
    assert dead.fused_ndcg > 0.8, render_summary(dead)
    assert dead.fused_ndcg < healthy.fused_ndcg, render_summary(dead)

    redundant = audit_suite(
        _fixed_suite(
            "synthetic-redundant-twins", [10, 9, 8, 0, 0, 0], [10, 9, 8, 0, 0, 0]
        )
    )
    print(render_summary(redundant))
    assert redundant.verdict is Verdict.FAIL, render_summary(redundant)
    assert all(
        channel.status is ChannelStatus.REDUNDANT
        for channel in redundant.channels
    ), render_summary(redundant)

    harmful = audit_suite(
        _fixed_suite(
            "synthetic-harmful-text", [10, 9, 8, 0, 0, 0], [0, 0, 0, 10, 9, 8]
        )
    )
    print(render_summary(harmful))
    assert harmful.verdict is Verdict.FAIL, render_summary(harmful)
    assert harmful.channel("text").status is ChannelStatus.HARMFUL, render_summary(
        harmful
    )
    assert harmful.channel("text").marginal < 0.0, render_summary(harmful)

    thin = audit_suite(healthy_suite(query_count=5))
    print(render_summary(thin))
    assert thin.verdict is Verdict.UNKNOWN, render_summary(thin)

    print("fused-channel ablation demo: all expectations hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
