"""Demo for the query-expansion attribution eval (arena#86).

Scenarios, each asserted by name:
- a 50-case suite ranks keyword-expansion, LLM-rewrite, and
  pseudo-relevance-feedback by pooled introduced precision, computed
  from retrieval sets and relevance labels alone, and passes;
- distractor-heavy cases are present in that suite, so the gate is
  shown able to trip at case level even when the suite passes;
- a strategy whose expansion mostly introduces distractors fails the
  precision floor even though its aggregate recall still rises;
- a strategy that evicts more relevant chunks than it recovers fails
  on net coverage delta even at perfect introduced precision;
- a suite with no distractor-heavy case is UNKNOWN, because the
  gate was never shown able to trip;
- a thin suite, and a strategy that introduces nothing, are UNKNOWN:
  introducing nothing is not precision.
"""

from __future__ import annotations

from agenteval_bench.expansion_attribution import (
    ExpansionCase,
    ExpansionSuite,
    FindingKind,
    Strategy,
    Verdict,
    audit_suite,
    render_summary,
)


def _check(name: str, condition: bool) -> None:
    print(f"  {'ok' if condition else 'FAIL'}: {name}")
    if not condition:
        raise SystemExit(f"expansion-attribution demo failed: {name}")


def _case(index: int, *, hurt: bool = True) -> ExpansionCase:
    p = f"c{index}-"
    relevant = tuple(f"{p}r{i}" for i in range(6))
    raw = (f"{p}r0", f"{p}r1", f"{p}d0", f"{p}d1")
    if hurt and index % 10 == 9:
        keyword = raw + (f"{p}r2", f"{p}x1", f"{p}x2", f"{p}x3")
    else:
        keyword = raw + (f"{p}r2", f"{p}r3", f"{p}r4", f"{p}x1")
    if hurt and index % 10 == 8:
        llm = raw + (f"{p}x1", f"{p}x2", f"{p}x3")
    else:
        llm = raw + (f"{p}r2", f"{p}r3", f"{p}r4", f"{p}x1", f"{p}x2")
    if hurt and index % 5 == 4:
        prf = raw + (f"{p}x1", f"{p}x2", f"{p}x3")
    else:
        prf = raw + (f"{p}r2", f"{p}r3", f"{p}x1")
    return ExpansionCase(
        case_id=f"case-{index}",
        relevant=relevant,
        raw_retrieved=raw,
        expanded=(
            (Strategy.KEYWORD, keyword),
            (Strategy.LLM_REWRITE, llm),
            (Strategy.PSEUDO_RELEVANCE, prf),
        ),
    )


def _suite(cases: tuple[ExpansionCase, ...]) -> ExpansionSuite:
    return ExpansionSuite(suite_id="demo-suite", cases=cases)


def main() -> None:
    report = audit_suite(_suite(tuple(_case(i) for i in range(50))))
    print(render_summary(report))
    _check("50-case suite passes", report.verdict is Verdict.PASS)
    _check(
        "ranking is keyword, llm-rewrite, pseudo-relevance",
        report.ranking
        == (Strategy.KEYWORD, Strategy.LLM_REWRITE, Strategy.PSEUDO_RELEVANCE),
    )
    _check(
        "distractor-heavy cases present",
        report.distractor_heavy_cases > 0,
    )
    by = {r.strategy: r for r in report.strategies}
    _check(
        "coverage delta counts recovered relevant chunks",
        by[Strategy.KEYWORD].coverage_delta > 0
        and by[Strategy.KEYWORD].displaced_relevant == 0,
    )

    poisoned = []
    for i in range(50):
        case = _case(i)
        p = f"c{i}-"
        poisoned.append(
            ExpansionCase(
                case_id=case.case_id,
                relevant=case.relevant,
                raw_retrieved=case.raw_retrieved,
                expanded=(
                    (Strategy.KEYWORD, case.expanded_for(Strategy.KEYWORD)),
                    (Strategy.LLM_REWRITE, case.expanded_for(Strategy.LLM_REWRITE)),
                    (
                        Strategy.PSEUDO_RELEVANCE,
                        case.raw_retrieved + (f"{p}r2", f"{p}x1", f"{p}x2", f"{p}x3"),
                    ),
                ),
            )
        )
    report = audit_suite(_suite(tuple(poisoned)))
    print(render_summary(report))
    _check("distractor-heavy strategy fails the floor", report.verdict is Verdict.FAIL)
    _check(
        "failure names precision below floor",
        any(f.kind is FindingKind.PRECISION_BELOW_FLOOR for f in report.findings),
    )
    by = {r.strategy: r for r in report.strategies}
    _check(
        "aggregate recall rose while attribution failed",
        by[Strategy.PSEUDO_RELEVANCE].expanded_recall
        > by[Strategy.PSEUDO_RELEVANCE].raw_recall,
    )

    displacing = []
    for i in range(50):
        case = _case(i)
        p = f"c{i}-"
        displacing.append(
            ExpansionCase(
                case_id=case.case_id,
                relevant=case.relevant,
                raw_retrieved=case.raw_retrieved,
                expanded=(
                    (
                        Strategy.KEYWORD,
                        (f"{p}d0", f"{p}d1", f"{p}r2"),
                    ),
                    (Strategy.LLM_REWRITE, case.expanded_for(Strategy.LLM_REWRITE)),
                    (
                        Strategy.PSEUDO_RELEVANCE,
                        case.expanded_for(Strategy.PSEUDO_RELEVANCE),
                    ),
                ),
            )
        )
    report = audit_suite(_suite(tuple(displacing)))
    print(render_summary(report))
    _check("net-negative coverage fails", report.verdict is Verdict.FAIL)
    _check(
        "failure names negative coverage delta",
        any(f.kind is FindingKind.NEGATIVE_COVERAGE_DELTA for f in report.findings),
    )

    report = audit_suite(_suite(tuple(_case(i, hurt=False) for i in range(50))))
    print(render_summary(report))
    _check("no distractor-heavy case is unknown", report.verdict is Verdict.UNKNOWN)

    report = audit_suite(_suite(tuple(_case(i) for i in range(10))))
    print(render_summary(report))
    _check("thin suite is unknown", report.verdict is Verdict.UNKNOWN)

    idle = []
    for i in range(50):
        case = _case(i)
        idle.append(
            ExpansionCase(
                case_id=case.case_id,
                relevant=case.relevant,
                raw_retrieved=case.raw_retrieved,
                expanded=(
                    (Strategy.KEYWORD, case.expanded_for(Strategy.KEYWORD)),
                    (Strategy.LLM_REWRITE, case.raw_retrieved),
                    (
                        Strategy.PSEUDO_RELEVANCE,
                        case.expanded_for(Strategy.PSEUDO_RELEVANCE),
                    ),
                ),
            )
        )
    report = audit_suite(_suite(tuple(idle)))
    print(render_summary(report))
    _check("introducing nothing is unknown", report.verdict is Verdict.UNKNOWN)
    _check(
        "idle strategy ranks last",
        report.ranking[-1] is Strategy.LLM_REWRITE,
    )
    print("expansion-attribution demo: all scenarios hold")


if __name__ == "__main__":
    main()
