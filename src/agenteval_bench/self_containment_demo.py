"""Demo for the retrieval-unit self-containment pre-gate (arena#97).

Scenarios, each asserted by name:
- a fully-named unit passes and is admitted;
- bare "the CEO" / "the acquisition" with no named entity fails;
- a dangling pronoun fails;
- a cross-sentence pronoun fails under the strict rule even though
  the previous sentence names the entity;
- an all-caps name fails undeclared and passes once declared;
- admission partitions PASS units from FAIL/UNKNOWN units.
"""

from __future__ import annotations

from agenteval_bench.self_containment import (
    RetrievalUnit,
    Verdict,
    evaluate_corpus,
    evaluate_unit,
    partition_admissible,
    render_summary,
)

GOOD = RetrievalUnit(
    "good",
    "Satya Nadella is CEO of Microsoft. Nadella called Microsoft's "
    "acquisition of Activision Blizzard a turning point for gaming.",
)
BARE = RetrievalUnit(
    "bare",
    "The CEO called the acquisition a turning point for the business.",
)
DANGLING = RetrievalUnit("dangling", "It was a turning point for the business.")
CROSS_SENTENCE = RetrievalUnit(
    "cross-sentence",
    "Microsoft reported record revenue. It also announced layoffs, "
    "which they said were unrelated.",
)
ACRONYM_UNDECLARED = RetrievalUnit(
    "acronym", "NASA launched the probe and it reached orbit."
)
ACRONYM_DECLARED = RetrievalUnit(
    "acronym-declared",
    "NASA launched the probe and it reached orbit.",
    declared_entities=("NASA",),
)
UNASSESSABLE = RetrievalUnit("numbers", "2024 3.5 17")


def _check(name: str, condition: bool) -> None:
    print(f"  {'ok' if condition else 'FAIL'}: {name}")
    if not condition:
        raise SystemExit(f"self-containment demo failed: {name}")


def main() -> None:
    corpus = evaluate_corpus(
        (GOOD, BARE, DANGLING, CROSS_SENTENCE, ACRONYM_DECLARED, UNASSESSABLE)
    )
    print(render_summary(corpus))
    _check("fully-named unit passes", evaluate_unit(GOOD).verdict is Verdict.PASS)
    _check("bare 'the CEO' fails", evaluate_unit(BARE).verdict is Verdict.FAIL)
    _check(
        "bare violations name both descriptions",
        len(evaluate_unit(BARE).violations) >= 2,
    )
    _check("dangling pronoun fails", evaluate_unit(DANGLING).verdict is Verdict.FAIL)
    _check(
        "cross-sentence pronoun fails strict rule",
        evaluate_unit(CROSS_SENTENCE).verdict is Verdict.FAIL,
    )
    _check(
        "all-caps name undeclared fails",
        evaluate_unit(ACRONYM_UNDECLARED).verdict is Verdict.FAIL,
    )
    _check(
        "all-caps name declared passes",
        evaluate_unit(ACRONYM_DECLARED).verdict is Verdict.PASS,
    )
    _check(
        "numbers-only unit is UNKNOWN, not PASS",
        evaluate_unit(UNASSESSABLE).verdict is Verdict.UNKNOWN,
    )
    admission = partition_admissible(
        (GOOD, BARE, DANGLING, CROSS_SENTENCE, ACRONYM_DECLARED, UNASSESSABLE)
    )
    _check(
        "admission admits only PASS units",
        [u.unit_id for u in admission.admitted] == ["good", "acronym-declared"],
    )
    _check(
        "admission rejects FAIL and UNKNOWN by id",
        admission.rejected_ids
        == ("bare", "dangling", "cross-sentence", "numbers"),
    )
    print("self-containment demo: all scenarios hold")


if __name__ == "__main__":
    main()
