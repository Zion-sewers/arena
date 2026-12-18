"""Seeded end-to-end demo of the multi-turn memory eval (arena#57).

Exit 0 only if every expectation holds:
- a faithful recorded memory layer PASSes all five suites;
- a summary that drops a decision and keeps the stale phrase FAILs
  SUMMARIZATION by name;
- a compaction that resurrects the stale value FAILs COMPACTION;
- a checkpoint where the contradiction loser resurfaces FAILs
  CONTRADICTION;
- retention that drops an error and keeps trivial noise FAILs
  NOISE_RETENTION;
- retrieval with zero delta FAILs RETRIEVAL_DELTA;
- an empty case is UNMEASURED, never a vacuous PASS.

Any failure raises, so CI can gate on this demo directly.
"""

from __future__ import annotations

import sys
from dataclasses import replace

from agenteval_bench.memory_eval import (
    CompactionCase,
    ContradictionCase,
    Episode,
    EpisodeKind,
    Fact,
    MemoryCase,
    MemoryDecision,
    MemoryVerdict,
    NoiseCase,
    RetrievalCase,
    RetrievalPair,
    SuiteKind,
    SummarizationCase,
    evaluate_memory,
)


def _good_case() -> MemoryCase:
    return MemoryCase(
        name="faithful-memory",
        summarization=SummarizationCase(
            summary=(
                "User prefers light mode and weekly summaries. "
                "Deploys go out on Tuesdays."
            ),
            decisions=(
                MemoryDecision("theme", ("light mode",), ("dark mode",)),
                MemoryDecision("cadence", ("weekly summaries",)),
                MemoryDecision("deploy-day", ("tuesdays",)),
            ),
        ),
        compaction=CompactionCase(
            seed=(
                Fact("theme", "dark", 1),
                Fact("theme", "light", 5),
                Fact("cadence", "weekly", 2),
            ),
            consolidated=(Fact("theme", "light", 5), Fact("cadence", "weekly", 2)),
        ),
        contradiction=ContradictionCase(
            key="theme",
            timeline=(Fact("theme", "dark", 1), Fact("theme", "light", 5)),
            checkpoints=((Fact("theme", "dark", 1),), (Fact("theme", "light", 5),)),
        ),
        noise=NoiseCase(
            episodes=(
                Episode("err-1", EpisodeKind.ERROR, 0.2),
                Episode("viol-1", EpisodeKind.VIOLATION, 0.1),
                Episode("log-1", EpisodeKind.LOG, 0.05),
                Episode("chat-1", EpisodeKind.TRIVIAL, 0.1),
            ),
            retained_ids=("err-1", "viol-1"),
        ),
        retrieval=RetrievalCase(
            pairs=(
                RetrievalPair("q1", True, False),
                RetrievalPair("q2", True, True),
                RetrievalPair("q3", True, False),
                RetrievalPair("q4", False, False),
            )
        ),
    )


def main() -> int:
    good = _good_case()
    report = evaluate_memory(good, require_all_suites=True)
    print(report.summary())
    assert report.verdict is MemoryVerdict.PASS, report.summary()
    assert len(report.checks) == 5 and not report.absent_suites

    assert good.summarization is not None
    assert good.compaction is not None
    assert good.contradiction is not None
    assert good.noise is not None
    assert good.retrieval is not None

    broken: list[tuple[MemoryCase, SuiteKind]] = [
        (
            replace(
                good,
                summarization=replace(
                    good.summarization,
                    summary="User prefers dark mode.",
                ),
            ),
            SuiteKind.SUMMARIZATION,
        ),
        (
            replace(
                good,
                compaction=replace(
                    good.compaction,
                    consolidated=(
                        Fact("theme", "dark", 1),
                        Fact("cadence", "weekly", 2),
                    ),
                ),
            ),
            SuiteKind.COMPACTION,
        ),
        (
            replace(
                good,
                contradiction=replace(
                    good.contradiction,
                    checkpoints=(
                        (Fact("theme", "dark", 1),),
                        (Fact("theme", "light", 5), Fact("theme", "dark", 1)),
                    ),
                ),
            ),
            SuiteKind.CONTRADICTION,
        ),
        (
            replace(
                good,
                noise=replace(good.noise, retained_ids=("viol-1", "log-1")),
            ),
            SuiteKind.NOISE_RETENTION,
        ),
        (
            replace(
                good,
                retrieval=RetrievalCase(
                    pairs=(
                        RetrievalPair("q1", True, True),
                        RetrievalPair("q2", False, False),
                    )
                ),
            ),
            SuiteKind.RETRIEVAL_DELTA,
        ),
    ]
    for case, suite in broken:
        report = evaluate_memory(case, require_all_suites=True)
        print(report.summary())
        assert report.verdict is MemoryVerdict.FAIL, report.summary()
        failing = [c for c in report.checks if c.verdict is MemoryVerdict.FAIL]
        assert [c.suite for c in failing] == [suite], report.summary()
        assert failing[0].violations, report.summary()

    empty = evaluate_memory(MemoryCase(name="empty"), require_all_suites=True)
    print(empty.summary())
    assert empty.verdict is MemoryVerdict.UNMEASURED, empty.summary()

    print("memory eval demo: all 7 expectations hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
