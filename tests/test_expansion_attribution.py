"""Tests for the query-expansion attribution eval (arena#86)."""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.expansion_attribution import (
    ExpansionCase,
    ExpansionError,
    ExpansionSuite,
    FindingKind,
    Strategy,
    Thresholds,
    Verdict,
    audit_suite,
    case_from_json,
    render_summary,
)


def _case(index: int, *, hurt: bool = True) -> ExpansionCase:
    p = f"c{index}-"
    relevant = tuple(f"{p}r{i}" for i in range(6))
    raw = (f"{p}r0", f"{p}r1", f"{p}d0", f"{p}d1")
    keyword = raw + (
        (f"{p}r2", f"{p}x1", f"{p}x2", f"{p}x3")
        if hurt and index % 10 == 9
        else (f"{p}r2", f"{p}r3", f"{p}r4", f"{p}x1")
    )
    llm = raw + (
        (f"{p}x1", f"{p}x2", f"{p}x3")
        if hurt and index % 10 == 8
        else (f"{p}r2", f"{p}r3", f"{p}r4", f"{p}x1", f"{p}x2")
    )
    prf = raw + (
        (f"{p}x1", f"{p}x2", f"{p}x3")
        if hurt and index % 5 == 4
        else (f"{p}r2", f"{p}r3", f"{p}x1")
    )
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


def _suite(cases, **kw) -> ExpansionSuite:
    return ExpansionSuite(suite_id="s", cases=tuple(cases), **kw)


def _replace(case: ExpansionCase, strategy: Strategy, ids) -> ExpansionCase:
    return ExpansionCase(
        case_id=case.case_id,
        relevant=case.relevant,
        raw_retrieved=case.raw_retrieved,
        expanded=tuple(
            (s, tuple(ids) if s is strategy else case.expanded_for(s))
            for s in Strategy
        ),
    )


def test_healthy_suite_passes_and_ranks_by_precision():
    report = audit_suite(_suite(_case(i) for i in range(50)))
    assert report.verdict is Verdict.PASS
    assert report.ranking == (
        Strategy.KEYWORD,
        Strategy.LLM_REWRITE,
        Strategy.PSEUDO_RELEVANCE,
    )
    by = {r.strategy: r for r in report.strategies}
    assert by[Strategy.KEYWORD].precision == pytest.approx(0.70)
    assert by[Strategy.LLM_REWRITE].precision == pytest.approx(0.5625)
    assert by[Strategy.PSEUDO_RELEVANCE].precision == pytest.approx(80 / 150)
    assert report.distractor_heavy_cases == 15
    assert report.min_precision == pytest.approx(80 / 150)


def test_ranking_is_deterministic_under_case_reorder():
    cases = [_case(i) for i in range(50)]
    forward = audit_suite(_suite(cases))
    backward = audit_suite(_suite(list(reversed(cases))))
    assert forward.ranking == backward.ranking
    assert forward.to_dict()["strategies"] == backward.to_dict()["strategies"]


def test_distractor_heavy_strategy_trips_floor_while_recall_rises():
    cases = [
        _replace(
            _case(i),
            Strategy.PSEUDO_RELEVANCE,
            _case(i).raw_retrieved
            + (f"c{i}-r2", f"c{i}-x1", f"c{i}-x2", f"c{i}-x3"),
        )
        for i in range(50)
    ]
    report = audit_suite(_suite(cases))
    assert report.verdict is Verdict.FAIL
    assert any(
        f.kind is FindingKind.PRECISION_BELOW_FLOOR for f in report.findings
    )
    by = {r.strategy: r for r in report.strategies}
    prf = by[Strategy.PSEUDO_RELEVANCE]
    assert prf.precision == pytest.approx(0.25)
    assert prf.expanded_recall > prf.raw_recall


def test_displacement_fails_even_at_perfect_precision():
    cases = [
        _replace(
            _case(i),
            Strategy.KEYWORD,
            (f"c{i}-d0", f"c{i}-d1", f"c{i}-r2"),
        )
        for i in range(50)
    ]
    report = audit_suite(_suite(cases))
    assert report.verdict is Verdict.FAIL
    by = {r.strategy: r for r in report.strategies}
    assert by[Strategy.KEYWORD].precision == 1.0
    assert by[Strategy.KEYWORD].coverage_delta == -50
    assert any(
        f.kind is FindingKind.NEGATIVE_COVERAGE_DELTA for f in report.findings
    )


def test_no_distractor_heavy_case_is_unknown_not_pass():
    report = audit_suite(_suite(_case(i, hurt=False) for i in range(50)))
    assert report.verdict is Verdict.UNKNOWN
    assert any(
        f.kind is FindingKind.NO_DISTRACTOR_HEAVY_CASE for f in report.findings
    )


def test_single_stray_distractor_does_not_satisfy_hurt_requirement():
    # One case with 1 introduced distractor (precision 0 on a set of
    # 1) must not count as distractor-heavy evidence.
    cases = [_case(i, hurt=False) for i in range(50)]
    cases[0] = _replace(
        cases[0],
        Strategy.KEYWORD,
        cases[0].raw_retrieved + ("c0-x9",),
    )
    report = audit_suite(_suite(cases))
    assert report.distractor_heavy_cases == 0
    assert report.verdict is Verdict.UNKNOWN


def test_thin_suite_is_unknown():
    report = audit_suite(_suite(_case(i) for i in range(49)))
    assert report.verdict is Verdict.UNKNOWN
    assert any(
        f.kind is FindingKind.INSUFFICIENT_CASES for f in report.findings
    )


def test_idle_strategy_is_unknown_and_ranks_last():
    cases = [
        _replace(_case(i), Strategy.LLM_REWRITE, _case(i).raw_retrieved)
        for i in range(50)
    ]
    report = audit_suite(_suite(cases))
    assert report.verdict is Verdict.UNKNOWN
    assert report.ranking[-1] is Strategy.LLM_REWRITE
    by = {r.strategy: r for r in report.strategies}
    assert by[Strategy.LLM_REWRITE].precision is None


def test_tiny_introduced_count_cannot_win_ranking_gate():
    # 24 introduced, all relevant: precision 1.0 but below the
    # evidence minimum, so UNKNOWN rather than a vacuous win.
    cases = []
    for i in range(50):
        case = _case(i)
        ids = case.raw_retrieved + ((f"c{i}-r2",) if i < 24 else ())
        cases.append(_replace(case, Strategy.LLM_REWRITE, ids))
    report = audit_suite(_suite(cases))
    assert report.verdict is Verdict.UNKNOWN
    assert any(
        f.kind is FindingKind.INSUFFICIENT_INTRODUCED for f in report.findings
    )


def test_floor_is_configurable_but_bounded():
    report = audit_suite(
        _suite(
            (_case(i) for i in range(50)),
            thresholds=Thresholds(precision_floor=0.65),
        )
    )
    assert report.verdict is Verdict.FAIL
    with pytest.raises(ExpansionError):
        Thresholds(precision_floor=0.0)
    with pytest.raises(ExpansionError):
        Thresholds(precision_floor=1.5)
    with pytest.raises(ExpansionError):
        Thresholds(precision_floor=True)  # type: ignore[arg-type]


def test_case_validation_refuses_malformed():
    base = _case(0)
    with pytest.raises(ExpansionError):
        ExpansionCase(
            case_id="x",
            relevant=(),
            raw_retrieved=base.raw_retrieved,
            expanded=base.expanded,
        )
    with pytest.raises(ExpansionError):
        _replace(base, Strategy.KEYWORD, ("a", "a"))
    with pytest.raises(ExpansionError):
        ExpansionCase(
            case_id="x",
            relevant=base.relevant,
            raw_retrieved=base.raw_retrieved,
            expanded=base.expanded[:2],
        )
    with pytest.raises(ExpansionError):
        _suite([_case(0), _case(0)])


def _suite_json(**overrides) -> str:
    data = {
        "suite_id": "s",
        "cases": [
            {
                "case_id": f"case-{i}",
                "relevant": [f"c{i}-r{j}" for j in range(6)],
                "raw_retrieved": [f"c{i}-r0", f"c{i}-d0"],
                "expanded": {
                    "keyword-expansion": [f"c{i}-r0", f"c{i}-r1"],
                    "llm-rewrite": [f"c{i}-r0", f"c{i}-x1"],
                    "pseudo-relevance-feedback": [f"c{i}-r0"],
                },
            }
            for i in range(50)
        ],
    }
    data.update(overrides)
    return json.dumps(data)


def test_json_round_trip_and_strict_refusals():
    suite = case_from_json(_suite_json())
    assert len(suite.cases) == 50
    with pytest.raises(ExpansionError):
        case_from_json("{not json")
    with pytest.raises(ExpansionError):
        case_from_json(_suite_json(extra=1))
    bad = json.loads(_suite_json())
    bad["cases"][0]["expanded"]["magic-expansion"] = []
    with pytest.raises(ExpansionError):
        case_from_json(json.dumps(bad))
    bad = json.loads(_suite_json())
    del bad["cases"][0]["expanded"]["llm-rewrite"]
    with pytest.raises(ExpansionError):
        case_from_json(json.dumps(bad))
    bad = json.loads(_suite_json())
    bad["thresholds"] = {"precision_floor": "high"}
    with pytest.raises(ExpansionError):
        case_from_json(json.dumps(bad))
    bad = json.loads(_suite_json())
    bad["cases"][0]["relevant"] = "c0-r0"
    with pytest.raises(ExpansionError):
        case_from_json(json.dumps(bad))


def test_render_summary_names_verdict_and_ranking():
    report = audit_suite(_suite(_case(i) for i in range(50)))
    text = render_summary(report)
    assert text.splitlines()[0] == "expansion-attribution verdict: pass"
    assert "strategy=keyword-expansion" in text


@settings(max_examples=60, deadline=None)
@given(
    relevant=st.sets(st.integers(0, 30), min_size=1, max_size=15),
    raw=st.sets(st.integers(0, 30), max_size=15),
    expanded=st.sets(st.integers(0, 30), max_size=15),
)
def test_attribution_matches_set_arithmetic(relevant, raw, expanded):
    def ids(values) -> tuple[str, ...]:
        return tuple(f"chunk-{v}" for v in sorted(values))

    case = ExpansionCase(
        case_id="prop",
        relevant=ids(relevant),
        raw_retrieved=ids(raw),
        expanded=tuple((s, ids(expanded)) for s in Strategy),
    )
    report = audit_suite(_suite([case]))
    introduced = expanded - raw
    for strategy_report in report.strategies:
        assert strategy_report.introduced == len(introduced)
        assert strategy_report.introduced_relevant == len(
            introduced & relevant
        )
        assert strategy_report.coverage_delta == len(
            introduced & relevant
        ) - len((raw - expanded) & relevant)
        if strategy_report.precision is not None:
            assert 0.0 <= strategy_report.precision <= 1.0
