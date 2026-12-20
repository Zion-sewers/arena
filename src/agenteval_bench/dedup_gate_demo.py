"""Demo for the dedup-before-aggregation gate (arena#85).

Scenarios, each asserted by name:
- a run with redelivered events passes, with the absorbed duplicates
  counted per source beside the scores;
- injecting 5 percent and 20 percent exact duplicates moves no
  aggregated score and flips no gate decision, while the raw
  un-deduped mean would have moved (the stage is load-bearing);
- a pipeline that aggregates before deduping, or never dedups,
  fails as a bypassed stage even with duplicates present;
- two events sharing a dedup key but disagreeing on score fail as
  identity reuse, and no aggregate is reported;
- the same event_id from two sources is two events, not a duplicate;
- too few unique events is UNKNOWN, never a vacuous pass.
"""

from __future__ import annotations

from agenteval_bench.dedup_gate import (
    DedupCase,
    FindingKind,
    Stage,
    TraceEvent,
    Verdict,
    audit_case,
    render_summary,
)


def _check(name: str, condition: bool) -> None:
    print(f"  {'ok' if condition else 'FAIL'}: {name}")
    if not condition:
        raise SystemExit(f"dedup-gate demo failed: {name}")


def _events(count: int = 40) -> tuple[TraceEvent, ...]:
    # Varied scores across two tasks and two sources, so duplication
    # of a subset would move a raw mean if dedup were bypassed.
    events = []
    for index in range(count):
        events.append(
            TraceEvent(
                source="worker-a" if index % 2 == 0 else "worker-b",
                event_id=f"evt-{index}",
                sequence=index,
                task="code" if index % 3 else "prose",
                score=0.35 + (index % 7) * 0.09,
            )
        )
    return tuple(events)


def main() -> None:
    base = _events()
    redelivered = base + base[:4] + base[10:12]
    report = audit_case(DedupCase(run_id="trace-redelivered", events=redelivered))
    print(render_summary(report))
    _check("redelivered run passes", report.verdict is Verdict.PASS)
    _check("six duplicates absorbed", report.duplicates_absorbed == 6)
    _check(
        "absorption counted per source",
        dict(report.absorbed_per_source) == {"worker-a": 3, "worker-b": 3},
    )
    _check(
        "invariance held at both injection rates",
        len(report.injections) == 2
        and all(i.max_score_delta == 0.0 for i in report.injections)
        and not any(i.gate_flipped for i in report.injections),
    )
    _check(
        "raw mean would have moved without dedup (load-bearing)",
        any(i.bypass_mean_delta > 0.001 for i in report.injections),
    )

    for stages, name in (
        ((Stage.INGEST, Stage.AGGREGATE, Stage.GATE), "no dedup stage"),
        (
            (Stage.INGEST, Stage.AGGREGATE, Stage.DEDUP, Stage.GATE),
            "aggregate before dedup",
        ),
    ):
        report = audit_case(
            DedupCase(
                run_id="trace-bypassed",
                events=redelivered,
                pipeline_stages=stages,
            )
        )
        print(render_summary(report))
        _check(f"bypassed pipeline fails ({name})", report.verdict is Verdict.FAIL)
        _check(
            f"bypass is named ({name})",
            any(f.kind is FindingKind.DEDUP_BYPASSED for f in report.findings),
        )

    conflicted = base + (
        TraceEvent(
            source=base[0].source,
            event_id=base[0].event_id,
            sequence=base[0].sequence,
            task=base[0].task,
            score=0.99,
        ),
    )
    report = audit_case(DedupCase(run_id="trace-conflict", events=conflicted))
    print(render_summary(report))
    _check("key conflict fails", report.verdict is Verdict.FAIL)
    _check("no aggregate reported on conflict", report.aggregate is None)

    two_sources = base + (
        TraceEvent(
            source="worker-c",
            event_id=base[0].event_id,
            sequence=base[0].sequence,
            task=base[0].task,
            score=base[0].score,
        ),
    )
    report = audit_case(DedupCase(run_id="trace-two-sources", events=two_sources))
    print(render_summary(report))
    _check(
        "same event_id from another source is a distinct event",
        report.unique_count == len(base) + 1
        and report.duplicates_absorbed == 0,
    )

    report = audit_case(DedupCase(run_id="trace-thin", events=_events(6)))
    print(render_summary(report))
    _check("too few unique events is unknown", report.verdict is Verdict.UNKNOWN)

    print("dedup-gate demo: all scenarios hold")


if __name__ == "__main__":
    main()
