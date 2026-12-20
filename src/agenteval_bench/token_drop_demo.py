"""Demo for the token drop-rate battery (arena#84).

Scenarios, each asserted by name:
- a healthy stratified run with a baseline passes, with the
  per-slice drop table beside the output metrics;
- a long-sequence slice collapsing at an 8 percent drop rate while
  the overall rate sits at 0.9 percent is a masked slice collapse
  and fails, even though the aggregate looks fine;
- output degradation with no drop-rate change is unexplained and
  fails: it may not be dismissed as noise;
- the same degradation with a matching drop-rate rise is attributed
  to dropping and does not fail on attribution grounds;
- a case missing the serving-load stratification is UNKNOWN, never
  a vacuous pass;
- dimensions partitioning different token sets fail as
  inconsistent telemetry.
"""

from __future__ import annotations

from dataclasses import replace

from agenteval_bench.token_drop import (
    Attribution,
    Dimension,
    DropCase,
    FindingKind,
    OutputMetrics,
    SliceRecord,
    Verdict,
    audit_case,
    render_summary,
)

HEALTHY = OutputMetrics(
    factual_accuracy=0.92,
    reasoning_consistency=0.90,
    hallucination_rate=0.03,
    latency_ms=120.0,
    completion_quality=0.91,
)
DEGRADED = replace(HEALTHY, factual_accuracy=0.82, hallucination_rate=0.09)


def _check(name: str, condition: bool) -> None:
    print(f"  {'ok' if condition else 'FAIL'}: {name}")
    if not condition:
        raise SystemExit(f"token-drop demo failed: {name}")


def _rec(
    dimension: Dimension,
    slice_name: str,
    tokens: int,
    dropped: int,
    output: OutputMetrics = HEALTHY,
) -> SliceRecord:
    return SliceRecord(
        dimension=dimension,
        slice=slice_name,
        tokens_total=tokens,
        dropped=dropped,
        rerouted=tokens // 100,
        fallback=tokens // 200,
        output=output,
    )


def _healthy_slices() -> tuple[SliceRecord, ...]:
    # Every dimension partitions 10,000 tokens, 100 dropped,
    # 100 rerouted, 50 fallback.
    return (
        _rec(Dimension.SEQUENCE_LENGTH, "short", 6000, 30),
        _rec(Dimension.SEQUENCE_LENGTH, "long", 4000, 70),
        _rec(Dimension.TOKEN_POSITION, "early", 5000, 20),
        _rec(Dimension.TOKEN_POSITION, "late", 5000, 80),
        _rec(Dimension.TASK_TYPE, "code", 5000, 60),
        _rec(Dimension.TASK_TYPE, "prose", 5000, 40),
        _rec(Dimension.SERVING_LOAD, "low", 7000, 46),
        _rec(Dimension.SERVING_LOAD, "high", 3000, 54),
    )


def _baseline_slices() -> tuple[SliceRecord, ...]:
    # Same partitions, half the drops, output a touch better.
    better = replace(HEALTHY, factual_accuracy=0.93)
    return tuple(
        replace(record, dropped=record.dropped // 2, output=better)
        for record in _healthy_slices()
    )


def main() -> None:
    healthy = DropCase(
        run_id="moe-healthy",
        slices=_healthy_slices(),
        baseline_slices=_baseline_slices(),
    )
    report = audit_case(healthy)
    print(render_summary(report))
    _check("healthy stratified run passes", report.verdict is Verdict.PASS)
    _check(
        "overall drop rate is the partition rate",
        abs(report.overall_drop_rate - 0.01) < 1e-12,
    )
    _check(
        "degraded rate keeps reroutes and fallbacks visible",
        abs(report.overall_degraded_rate - 0.025) < 1e-12,
    )

    masked_slices = (
        _rec(Dimension.SEQUENCE_LENGTH, "short", 9000, 10),
        _rec(Dimension.SEQUENCE_LENGTH, "long", 1000, 80),
        _rec(Dimension.TOKEN_POSITION, "early", 5000, 30),
        _rec(Dimension.TOKEN_POSITION, "late", 5000, 60),
        _rec(Dimension.TASK_TYPE, "code", 5000, 40),
        _rec(Dimension.TASK_TYPE, "prose", 5000, 50),
        _rec(Dimension.SERVING_LOAD, "low", 7000, 40),
        _rec(Dimension.SERVING_LOAD, "high", 3000, 50),
    )
    masked = DropCase(
        run_id="moe-masked-collapse",
        slices=masked_slices,
        baseline_slices=tuple(
            replace(record, dropped=record.dropped // 2)
            for record in masked_slices
        ),
    )
    report = audit_case(masked)
    print(render_summary(report))
    _check("masked slice collapse fails", report.verdict is Verdict.FAIL)
    _check(
        "aggregate stayed inside budget while the slice collapsed",
        report.overall_drop_rate <= 0.02
        and any(
            f.kind is FindingKind.MASKED_SLICE_COLLAPSE for f in report.findings
        ),
    )

    unexplained_slices = tuple(
        replace(record, output=DEGRADED)
        if record.dimension is Dimension.TASK_TYPE and record.slice == "code"
        else record
        for record in _healthy_slices()
    )
    unexplained = DropCase(
        run_id="moe-unexplained",
        slices=unexplained_slices,
        baseline_slices=_healthy_slices(),
    )
    report = audit_case(unexplained)
    print(render_summary(report))
    _check("unexplained degradation fails", report.verdict is Verdict.FAIL)
    _check(
        "degradation without a drop change is named unexplained",
        any(
            f.kind is FindingKind.UNEXPLAINED_DEGRADATION
            for f in report.findings
        ),
    )

    attributed_current = tuple(
        replace(record, dropped=90, output=DEGRADED)
        if record.dimension is Dimension.TASK_TYPE and record.slice == "code"
        else replace(record, dropped=90)
        if record.tokens_total == 5000
        else record
        for record in _healthy_slices()
    )
    # Rebalance the non-5000-token dimensions to the same dropped
    # total (180) so every dimension partitions the same tokens.
    attributed_current = tuple(
        replace(record, dropped=108)
        if record.slice == "short"
        else replace(record, dropped=72)
        if record.slice == "long"
        else replace(record, dropped=126)
        if record.slice == "low"
        else replace(record, dropped=54)
        if record.slice == "high"
        else record
        for record in attributed_current
    )
    attributed_baseline = tuple(
        replace(record, dropped=25)
        if record.dimension is Dimension.TASK_TYPE and record.slice == "code"
        else replace(record, dropped=75)
        if record.dimension is Dimension.TASK_TYPE
        else record
        for record in _healthy_slices()
    )
    attributed = DropCase(
        run_id="moe-attributed",
        slices=attributed_current,
        baseline_slices=attributed_baseline,
    )
    report = audit_case(attributed)
    print(render_summary(report))
    code = next(
        s
        for s in report.slices
        if s.record.dimension is Dimension.TASK_TYPE and s.record.slice == "code"
    )
    _check(
        "degradation with a matching drop rise is attributed",
        code.attribution is Attribution.ATTRIBUTED,
    )

    missing = DropCase(
        run_id="moe-missing-load",
        slices=tuple(
            record
            for record in _healthy_slices()
            if record.dimension is not Dimension.SERVING_LOAD
        ),
        baseline_slices=_baseline_slices(),
    )
    report = audit_case(missing)
    print(render_summary(report))
    _check("missing serving-load stratification is unknown",
           report.verdict is Verdict.UNKNOWN)
    _check(
        "missing dimension is named",
        report.missing_dimensions == (Dimension.SERVING_LOAD,),
    )

    inconsistent = DropCase(
        run_id="moe-inconsistent",
        slices=tuple(
            replace(record, tokens_total=4000, dropped=40)
            if record.slice == "code"
            else record
            for record in _healthy_slices()
        ),
        baseline_slices=_baseline_slices(),
    )
    report = audit_case(inconsistent)
    print(render_summary(report))
    _check("inconsistent partitions fail", report.verdict is Verdict.FAIL)
    _check(
        "partition inconsistency is named",
        any(
            f.kind is FindingKind.PARTITION_INCONSISTENT
            for f in report.findings
        ),
    )

    print("token-drop demo: all scenarios hold")


if __name__ == "__main__":
    main()
