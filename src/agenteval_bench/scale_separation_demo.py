"""Demo for scale-separated reporting (arena#101).

A benign swap of two independent reads collapses the positional
end-to-end score from 1.0 to 0.0 while every stratum stays
bit-identical; the gate passes on the strata, fails a trace whose
small subtask collapses inside a healthy step mean, and refuses
to pass stability it never measured.
"""

from __future__ import annotations

from agenteval_bench.scale_separation import (
    ScalePolicy,
    ScaleVerdict,
    StepRecord,
    TraceRecord,
    check_release_gate,
    positional_end_to_end_score,
    render_gate_summary,
    reorder_trace,
)

POLICY = ScalePolicy(
    step_floor=0.8, subtask_floor=0.8, trajectory_floor=0.8,
    stability_bound=0.2,
)

TRACE = TraceRecord(
    trace_id="demo-trace",
    outcome_score=0.9,
    steps=(
        StepRecord("read_orders", "gather", 0.95,
                   output="orders loaded\n  42 rows"),
        StepRecord("read_inventory", "gather", 0.90,
                   output="inventory loaded 17 rows"),
        StepRecord("join_tables", "analyze", 0.92,
                   depends_on=("read_orders", "read_inventory")),
        StepRecord("rank_items", "analyze", 0.88,
                   depends_on=("join_tables",)),
        StepRecord("draft_summary", "report", 0.91,
                   depends_on=("rank_items",)),
        StepRecord("check_totals", "report", 0.93,
                   depends_on=("draft_summary",)),
    ),
)


def main() -> None:
    expected = [s.step_id for s in TRACE.steps]
    swapped_order = ["read_inventory", "read_orders", *expected[2:]]
    swapped = reorder_trace(TRACE, swapped_order)

    canonical_global = positional_end_to_end_score(TRACE, expected)
    swapped_global = positional_end_to_end_score(swapped, expected)
    print(f"positional end-to-end: {canonical_global:.1f} -> "
          f"{swapped_global:.1f} on a benign reorder")
    assert canonical_global - swapped_global >= 0.7

    result = check_release_gate(
        TRACE, POLICY, deformed_traces=(swapped,), expected_order=expected
    )
    print(render_gate_summary(result))
    assert result.verdict is ScaleVerdict.PASS, result.reasons
    assert result.max_stratum_diff == 0.0

    # A small failing subtask inside a healthy step mean: the
    # coarsened stratum catches what the global number hides.
    steps = [StepRecord(f"big_{i}", "big", 1.0) for i in range(9)]
    steps.append(StepRecord("small_0", "small", 0.1))
    collapsed = TraceRecord(
        trace_id="demo-collapsed", outcome_score=0.95, steps=tuple(steps)
    )
    result = check_release_gate(
        collapsed, POLICY, deformed_traces=(collapsed,)
    )
    print(render_gate_summary(result))
    assert result.verdict is ScaleVerdict.FAIL, result.reasons

    # Stability never measured cannot gate.
    result = check_release_gate(TRACE, POLICY)
    assert result.verdict is ScaleVerdict.UNKNOWN, result.reasons
    print("scale-separation demo: global swings 1.0, strata diff 0.0, "
          "collapsed subtask FAIL, unmeasured stability UNKNOWN")


if __name__ == "__main__":
    main()
