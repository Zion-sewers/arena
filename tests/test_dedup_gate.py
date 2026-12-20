"""Dedup-before-aggregation gate (arena#85).

Acceptance: injecting 5%/20% exact duplicates changes no aggregated
score beyond floating-point noise; the dedup key includes source
identity; a metric over an un-deduped stream fails; per-run
duplicate-absorption counts are recorded alongside scores. The
disabled-dedup tripwire is exercised three ways: a declared bypass
FAILs, aggregate() refuses a raw stream by type, and the raw mean
over a duplicated stream demonstrably moves (load-bearing proof).
"""

from __future__ import annotations

import json
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.dedup_gate import (
    DedupCase,
    DedupedStream,
    DedupGateError,
    FindingKind,
    Stage,
    Thresholds,
    TraceEvent,
    Verdict,
    aggregate,
    audit_case,
    case_from_json,
    dedup_stage,
    inject_duplicates,
)


def _events(count: int = 40) -> tuple[TraceEvent, ...]:
    return tuple(
        TraceEvent(
            source="worker-a" if index % 2 == 0 else "worker-b",
            event_id=f"evt-{index}",
            sequence=index,
            task="code" if index % 3 else "prose",
            score=0.35 + (index % 7) * 0.09,
        )
        for index in range(count)
    )


def _kinds(report) -> set[FindingKind]:
    return {f.kind for f in report.findings}


# --- invariance acceptance -------------------------------------------------


@pytest.mark.parametrize("rate", [0.05, 0.20])
def test_injected_duplicates_do_not_move_scores(rate: float) -> None:
    base = _events()
    before = aggregate(dedup_stage(base))
    duplicated = inject_duplicates(base, rate)
    after = aggregate(dedup_stage(duplicated))
    assert after.count == before.count
    assert after.mean_score == pytest.approx(before.mean_score, abs=1e-12)
    assert after.pass_rate == pytest.approx(before.pass_rate, abs=1e-12)
    assert after.gate_pass is before.gate_pass
    assert after.per_task == before.per_task


def test_audit_reports_invariance_at_both_rates() -> None:
    report = audit_case(DedupCase(run_id="r", events=_events()))
    assert report.verdict is Verdict.PASS
    assert [i.rate for i in report.injections] == [0.05, 0.20]
    assert [i.injected for i in report.injections] == [2, 8]
    assert all(i.max_score_delta == 0.0 for i in report.injections)
    assert FindingKind.INVARIANCE_HELD in _kinds(report)


def test_duplication_of_every_event_is_absorbed() -> None:
    base = _events()
    stream = dedup_stage(base + base + tuple(reversed(base)))
    assert stream.unique_count == len(base)
    assert stream.duplicates_absorbed == 2 * len(base)
    assert aggregate(stream) == aggregate(dedup_stage(base))


def test_reordering_alone_does_not_move_scores() -> None:
    base = list(_events())
    random.Random(85).shuffle(base)
    assert aggregate(dedup_stage(tuple(base))) == aggregate(
        dedup_stage(_events())
    )


# --- disabled-dedup tripwire ----------------------------------------------


def test_raw_stream_aggregation_is_refused_by_type() -> None:
    with pytest.raises(DedupGateError, match="un-deduped"):
        aggregate(_events())  # type: ignore[arg-type]


def test_hand_assembled_stream_is_refused() -> None:
    with pytest.raises(DedupGateError, match="minted by dedup_stage"):
        DedupedStream(events=_events(), input_count=40, absorbed_total=0,
                      absorbed_per_source=())


@pytest.mark.parametrize(
    "stages",
    [
        (Stage.INGEST, Stage.AGGREGATE, Stage.GATE),
        (Stage.INGEST, Stage.AGGREGATE, Stage.DEDUP, Stage.GATE),
        (Stage.INGEST, Stage.DEDUP, Stage.GATE),
    ],
)
def test_bypassed_pipeline_fails_with_duplicates_present(stages) -> None:
    base = _events()
    report = audit_case(
        DedupCase(
            run_id="r", events=base + base[:8], pipeline_stages=stages
        )
    )
    assert report.verdict is Verdict.FAIL
    assert FindingKind.DEDUP_BYPASSED in _kinds(report)


def test_bypass_would_move_the_raw_mean() -> None:
    # Load-bearing proof: without the stage, the same duplication
    # moves the mean; the audit records that delta per injection.
    report = audit_case(DedupCase(run_id="r", events=_events()))
    assert any(i.bypass_mean_delta > 0.001 for i in report.injections)
    base = _events()
    duplicated = inject_duplicates(base, 0.20)
    raw_mean = sum(e.score for e in duplicated) / len(duplicated)
    deduped_mean = aggregate(dedup_stage(duplicated)).mean_score
    assert abs(raw_mean - deduped_mean) > 0.001


# --- key identity -----------------------------------------------------------


def test_same_event_id_from_another_source_is_distinct() -> None:
    base = _events()
    twin = TraceEvent(
        source="worker-c",
        event_id=base[0].event_id,
        sequence=base[0].sequence,
        task=base[0].task,
        score=base[0].score,
    )
    stream = dedup_stage(base + (twin,))
    assert stream.unique_count == len(base) + 1
    assert stream.duplicates_absorbed == 0


def test_same_content_new_sequence_is_a_new_event() -> None:
    base = _events()
    later = TraceEvent(
        source=base[0].source,
        event_id=base[0].event_id,
        sequence=base[0].sequence + 1000,
        task=base[0].task,
        score=base[0].score,
    )
    assert dedup_stage(base + (later,)).duplicates_absorbed == 0


@pytest.mark.parametrize(
    "conflict",
    [
        {"task": "prose", "score": 0.35},
        {"task": "code", "score": 0.99},
    ],
)
def test_key_conflict_fails_and_reports_no_aggregate(conflict) -> None:
    base = _events()
    # base[1] is task=code score=0.44; both conflicts reuse its key.
    bad = TraceEvent(
        source=base[1].source,
        event_id=base[1].event_id,
        sequence=base[1].sequence,
        task=conflict["task"],
        score=conflict["score"] if conflict["task"] == "code" else base[1].score,
    )
    report = audit_case(DedupCase(run_id="r", events=base + (bad,)))
    assert report.verdict is Verdict.FAIL
    assert FindingKind.KEY_CONFLICT in _kinds(report)
    assert report.aggregate is None
    assert report.injections == ()
    with pytest.raises(DedupGateError, match="key conflict"):
        dedup_stage(base + (bad,))


# --- absorption reporting ---------------------------------------------------


def test_absorption_counts_recorded_alongside_scores() -> None:
    base = _events()
    report = audit_case(
        DedupCase(run_id="r", events=base + base[:4] + base[10:12])
    )
    assert report.verdict is Verdict.PASS
    assert report.input_count == 46
    assert report.unique_count == 40
    assert report.duplicates_absorbed == 6
    assert report.absorption_rate == pytest.approx(6 / 46)
    assert dict(report.absorbed_per_source) == {
        "worker-a": 3,
        "worker-b": 3,
    }
    payload = report.to_dict()
    assert payload["duplicates_absorbed"] == 6
    assert payload["aggregate"]["count"] == 40


def test_thin_stream_is_unknown_not_vacuous_pass() -> None:
    report = audit_case(DedupCase(run_id="r", events=_events(6)))
    assert report.verdict is Verdict.UNKNOWN
    assert FindingKind.INSUFFICIENT_EVENTS in _kinds(report)


def test_gate_decision_uses_deduped_mean() -> None:
    # Duplicating low scorers must not drag the gate under threshold.
    base = _events()
    low = tuple(e for e in base if e.score < 0.5)
    report = audit_case(DedupCase(run_id="r", events=base + low * 5))
    assert report.aggregate is not None
    assert report.aggregate.gate_pass is aggregate(dedup_stage(base)).gate_pass
    assert report.verdict is Verdict.PASS


# --- property: arbitrary duplication is invariant ---------------------------


@st.composite
def _event_sets(draw) -> tuple[TraceEvent, ...]:
    count = draw(st.integers(min_value=1, max_value=30))
    return tuple(
        TraceEvent(
            source=draw(st.sampled_from(["s1", "s2"])),
            event_id=f"evt-{index}",
            sequence=index,
            task=draw(st.sampled_from(["code", "prose"])),
            score=draw(st.floats(min_value=-1000.0, max_value=1000.0)),
        )
        for index in range(count)
    )


@given(events=_event_sets(), copies=st.integers(min_value=0, max_value=3),
       seed=st.integers(min_value=0, max_value=10_000))
@settings(max_examples=60, deadline=None)
def test_property_arbitrary_duplication_and_reorder_invariant(
    events, copies, seed
) -> None:
    duplicated = list(events) * (1 + copies)
    random.Random(seed).shuffle(duplicated)
    assert aggregate(dedup_stage(tuple(duplicated))) == aggregate(
        dedup_stage(events)
    )


# --- strict authoring ---------------------------------------------------------


def _case_json(**overrides) -> str:
    doc = {
        "run_id": "r",
        "events": [
            {
                "source": e.source,
                "event_id": e.event_id,
                "sequence": e.sequence,
                "task": e.task,
                "score": e.score,
            }
            for e in _events()
        ],
    }
    doc.update(overrides)
    return json.dumps(doc)


def test_case_from_json_round_trip() -> None:
    case = case_from_json(_case_json())
    assert audit_case(case).verdict is Verdict.PASS


@pytest.mark.parametrize(
    "text",
    [
        _case_json(extra=1),
        _case_json(events=[{"source": "s"}]),
        _case_json(pipeline_stages=["ingest", "dedup", "dedup"]),
        _case_json(pipeline_stages=["ingest", "magic", "aggregate"]),
        _case_json(thresholds={"invariance_epsilon": 0.5}),
        _case_json(thresholds={"min_unique_events": True}),
        (
            '{"run_id": "r", "events": [{"source": "s", "event_id": "e",'
            ' "sequence": 0, "task": "code", "score": NaN}]}'
        ),
        "not json",
    ],
)
def test_strict_json_refusals(text: str) -> None:
    with pytest.raises(DedupGateError):
        case_from_json(text)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"source": " ", "event_id": "e", "sequence": 0, "task": "t",
         "score": 0.5},
        {"source": "s", "event_id": "e", "sequence": -1, "task": "t",
         "score": 0.5},
        {"source": "s", "event_id": "e", "sequence": True, "task": "t",
         "score": 0.5},
        {"source": "s", "event_id": "e", "sequence": 0, "task": "t",
         "score": float("nan")},
        {"source": "s", "event_id": "e", "sequence": 0, "task": "t",
         "score": float("inf")},
    ],
)
def test_event_validation(kwargs) -> None:
    with pytest.raises(DedupGateError):
        TraceEvent(**kwargs)


def test_thresholds_validation() -> None:
    with pytest.raises(DedupGateError):
        Thresholds(invariance_epsilon=0.01)
    with pytest.raises(DedupGateError):
        Thresholds(min_unique_events=0)
    with pytest.raises(DedupGateError):
        DedupCase(run_id="r", events=())


# --- score scale: finite scores on a declared scale (hetero refutation) ----


def test_unnormalized_finite_scores_are_accepted() -> None:
    # Exact refuted case: a valid 0-100 benchmark score is not a rate.
    event = TraceEvent(
        source="s", event_id="e", sequence=0, task="code", score=87.5
    )
    assert event.score == 87.5
    negative = TraceEvent(
        source="s", event_id="e2", sequence=1, task="code", score=-12.5
    )
    assert negative.score == -12.5


def test_unnormalized_scale_audit_is_invariant() -> None:
    events = tuple(
        TraceEvent(
            source="worker-a" if index % 2 == 0 else "worker-b",
            event_id=f"evt-{index}",
            sequence=index,
            task="code" if index % 3 else "prose",
            score=35.0 + (index % 7) * 9.0,
        )
        for index in range(40)
    )
    thresholds = Thresholds(pass_threshold=50.0, gate_threshold=60.0)
    report = audit_case(
        DedupCase(run_id="r", events=events + events[:6],
                  thresholds=thresholds)
    )
    assert report.verdict is Verdict.PASS
    assert report.aggregate is not None
    assert report.aggregate.mean_score > 1.0
    assert report.aggregate.gate_pass is (
        report.aggregate.mean_score >= 60.0
    )
    assert all(i.max_score_delta == 0.0 for i in report.injections)


def test_unnormalized_case_from_json() -> None:
    doc = {
        "run_id": "r",
        "thresholds": {"pass_threshold": 50.0, "gate_threshold": 60.0},
        "events": [
            {
                "source": "s",
                "event_id": f"e{index}",
                "sequence": index,
                "task": "code",
                "score": 40.0 + index,
            }
            for index in range(40)
        ],
    }
    assert audit_case(case_from_json(json.dumps(doc))).verdict is Verdict.PASS


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "87"])
def test_non_finite_or_non_numeric_scores_refused(bad) -> None:
    with pytest.raises(DedupGateError):
        TraceEvent(source="s", event_id="e", sequence=0, task="t",
                   score=bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pass_threshold": float("nan")},
        {"gate_threshold": float("inf")},
        {"pass_threshold": True},
    ],
)
def test_non_finite_thresholds_refused(kwargs) -> None:
    with pytest.raises(DedupGateError):
        Thresholds(**kwargs)


def test_huge_finite_scores_do_not_overflow_the_mean() -> None:
    events = tuple(
        TraceEvent(source="s", event_id=f"e{index}", sequence=index,
                   task="code", score=1e308)
        for index in range(40)
    )
    thresholds = Thresholds(pass_threshold=1e307, gate_threshold=1e307)
    report = audit_case(
        DedupCase(run_id="r", events=events, thresholds=thresholds)
    )
    assert report.verdict is Verdict.PASS
    assert report.aggregate is not None
    assert report.aggregate.mean_score == pytest.approx(1e308)
    assert all(i.max_score_delta == 0.0 for i in report.injections)
    assert all(i.bypass_mean_delta == 0.0 for i in report.injections)


def test_report_echoes_declared_thresholds() -> None:
    thresholds = Thresholds(pass_threshold=50.0, gate_threshold=60.0)
    report = audit_case(
        DedupCase(run_id="r", events=_events(), thresholds=thresholds)
    )
    assert report.to_dict()["thresholds"] == {
        "pass_threshold": 50.0,
        "gate_threshold": 60.0,
        "min_unique_events": 20,
        "invariance_epsilon": 1e-12,
    }
