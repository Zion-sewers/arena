"""Demo for the tail-ratio gate (arena#107).

The chapter's own A/B pair. System A averages 100ms with every
request between 90 and 110ms. System B averages 80ms while 5
percent of requests take 500ms. A mean-based gate crowns B; the
tail gate passes A and rejects B, and the comparison records B as
a regression even though its mean improved. A declared slow slice
is then attributed by name while the blended headline still fails.
"""

from __future__ import annotations

from agenteval_bench.tail_ratio import (
    ComparisonClass,
    LatencyRecord,
    TailPolicy,
    TailSignal,
    TailVerdict,
    compare_tail_gate,
    evaluate_tail_gate,
    render_gate_summary,
)

POLICY = TailPolicy(sla_p99_ms=200.0, max_tail_ratio=3.0, min_samples=100)


def system_a() -> tuple[LatencyRecord, ...]:
    # 50 at 95ms and 50 at 105ms: mean exactly 100ms, tight shape.
    return tuple(
        LatencyRecord(f"case-{i}", 95.0 if i < 50 else 105.0, "chat")
        for i in range(100)
    )


def system_b() -> tuple[LatencyRecord, ...]:
    fast = [LatencyRecord(f"case-{i}", 57.89473684210526, "chat") for i in range(95)]
    slow = [LatencyRecord(f"case-{95 + i}", 500.0, "chat") for i in range(5)]
    return tuple(fast + slow)


def bimodal() -> tuple[LatencyRecord, ...]:
    fast = [LatencyRecord(f"fast-{i}", 50.0, "chat") for i in range(90)]
    slow = [LatencyRecord(f"slow-{i}", 800.0, "batch-export") for i in range(10)]
    return tuple(fast + slow)


def main() -> None:
    a = evaluate_tail_gate(system_a(), POLICY)
    b = evaluate_tail_gate(system_b(), POLICY)
    print("system A (mean 100ms, tight):")
    print(render_gate_summary(a))
    print("system B (mean 80ms, 5 percent at 500ms):")
    print(render_gate_summary(b))
    assert a.summary.mean_ms > b.summary.mean_ms, "mean gate would crown B"
    assert a.verdict is TailVerdict.PASS
    assert b.verdict is TailVerdict.FAIL
    assert TailSignal.TAIL_PATHOLOGY in b.signals

    comparison = compare_tail_gate(system_a(), system_b(), POLICY)
    print(
        f"comparison A to B: {comparison.classification.value} "
        f"(mean delta {comparison.mean_delta_ms:.4f}ms)"
    )
    assert comparison.classification is ComparisonClass.REGRESSION

    mixed = evaluate_tail_gate(
        bimodal(), TailPolicy(sla_p99_ms=1000.0, max_tail_ratio=3.0)
    )
    print("bimodal workload, declared slow slice:")
    print(render_gate_summary(mixed))
    assert mixed.verdict is TailVerdict.FAIL, "attribution never rescues headline"
    assert mixed.worst_slice == "batch-export"
    print("tail-ratio demo PASS")


if __name__ == "__main__":
    main()
