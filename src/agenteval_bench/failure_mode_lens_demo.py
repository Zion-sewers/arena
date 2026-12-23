"""Demo for the failure-mode lens battery (arena#100).

Scenarios, each asserted by name:
- the same regime re-run under fresh trace ids produces zero novel
  nodes or edges and releases;
- four poisoned traces (5 retries, 5 tool errors, 20 turns) in a
  batch of 22 create novel nodes and a novel edge and block the
  release, while the naive pass rate stays above 0.5, proving the
  aggregate is blind to the regime change;
- an empty candidate batch is UNKNOWN, never a vacuous pass;
- an out-of-range regime lands in the overflow node and is flagged,
  not clamped into a healthy interval;
- graphs built under different declared configs refuse to compare;
- with ``--case examples/failure-mode-lens-case.json``, the recorded
  case file is parsed strictly and audited: the poisoned candidate
  must FAIL with novel structure, so the shipped example is exercised
  in CI instead of sitting dead.
"""

from __future__ import annotations

import argparse
import pathlib

from agenteval_bench.failure_mode_lens import (
    LensConfig,
    LensError,
    TraceRecord,
    Verdict,
    audit_case,
    build_graph,
    case_from_json,
    compare_graphs,
    naive_pass_rate,
    render_summary,
)


def _check(name: str, condition: bool) -> None:
    print(f"  {'ok' if condition else 'FAIL'}: {name}")
    if not condition:
        raise SystemExit(f"failure-mode-lens demo failed: {name}")


def _healthy(prefix: str) -> tuple[TraceRecord, ...]:
    # Eighteen ordinary traces: low failure load, short turns,
    # twelve passing. The reference regime.
    return tuple(
        TraceRecord(
            trace_id=f"{prefix}-{index}",
            retries=index % 2,
            tool_errors=(index // 3) % 2,
            turns=3 + index % 5,
            passed=index < 12,
        )
        for index in range(18)
    )


def _poisoned(prefix: str) -> tuple[TraceRecord, ...]:
    return tuple(
        TraceRecord(
            trace_id=f"{prefix}-{index}",
            retries=5,
            tool_errors=5,
            turns=20,
            passed=False,
        )
        for index in range(4)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Failure-mode lens battery demo (arena#100)."
    )
    parser.add_argument(
        "--case",
        type=pathlib.Path,
        default=None,
        help="recorded case JSON to audit; must FAIL on novel structure",
    )
    args = parser.parse_args()
    config = LensConfig()
    reference = build_graph(_healthy("ref"), config)

    rerun = build_graph(_healthy("cand"), config)
    report = compare_graphs(reference, rerun)
    print(render_summary(report))
    _check("same regime re-run passes", report.verdict is Verdict.PASS)
    _check(
        "same regime re-run has zero novel structure",
        not report.novel_nodes and not report.novel_edges,
    )
    _check("same regime re-run releases", report.release_allowed)

    poisoned_batch = _healthy("cand") + _poisoned("poison")
    candidate = build_graph(poisoned_batch, config)
    report = compare_graphs(reference, candidate)
    print(render_summary(report))
    _check("injected failure mode fails", report.verdict is Verdict.FAIL)
    _check("injected failure mode has novel nodes", bool(report.novel_nodes))
    _check("injected failure mode has novel edges", bool(report.novel_edges))
    _check("injected failure mode blocks release", not report.release_allowed)
    _check(
        "naive pass rate stays above 0.5 on the poisoned batch",
        naive_pass_rate(candidate) > 0.5,
    )

    empty = build_graph((), config)
    report = compare_graphs(reference, empty)
    print(render_summary(report))
    _check("empty candidate is unknown", report.verdict is Verdict.UNKNOWN)
    _check("empty candidate does not release", not report.release_allowed)

    overflow_batch = _healthy("cand") + (
        TraceRecord(
            trace_id="runaway-0",
            retries=40,
            tool_errors=40,
            turns=60,
            passed=False,
        ),
    )
    report = compare_graphs(
        reference, build_graph(overflow_batch, config)
    )
    print(render_summary(report))
    _check("out-of-range regime fails", report.verdict is Verdict.FAIL)
    _check(
        "out-of-range regime lands in the overflow node",
        (config.resolution, 12) in report.novel_nodes,
    )

    other = build_graph(_healthy("cand"), LensConfig(resolution=4))
    try:
        compare_graphs(reference, other)
    except LensError:
        _check("different declared configs refuse to compare", True)
    else:
        _check("different declared configs refuse to compare", False)

    if args.case is not None:
        recorded = audit_case(
            case_from_json(args.case.read_text(encoding="utf-8"))
        )
        print(render_summary(recorded))
        _check(
            "recorded case file fails on novel structure",
            recorded.verdict is Verdict.FAIL
            and bool(recorded.novel_nodes)
            and bool(recorded.novel_edges)
            and not recorded.release_allowed,
        )

    print("failure-mode-lens demo: all scenarios hold")


if __name__ == "__main__":
    main()
