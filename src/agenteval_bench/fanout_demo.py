"""Bounded fan-out demo (arena#90): ceilings hold under 10x load.

Run: PYTHONPATH=src python -m agenteval_bench.fanout_demo

Measures peak live workers for a declared case-dispatch ceiling of 3
at 10 and at 100 items: the peak must not move. Then shows the
config check refusing a declaration with no rationale and a single
global declaration shared by judge calls and case dispatch.
"""

from __future__ import annotations

import threading
import time

from agenteval_bench.fanout import (
    BoundAxis,
    FanOutCeiling,
    FanOutConfig,
    FanOutError,
    bounded_map,
    parse_fanout_config,
)


def _peak_workers(item_count: int, declaration: FanOutCeiling) -> int:
    lock = threading.Lock()
    live = 0
    peak = 0

    def work(item: int) -> int:
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.01)
        with lock:
            live -= 1
        return item

    results = bounded_map(list(range(item_count)), work, declaration)
    assert results == list(range(item_count)), "order must be preserved"
    return peak


def main() -> None:
    declaration = FanOutCeiling(
        ceiling=3,
        rationale="Demo: three CPU-bound workers, recorded as such.",
        bound_axis=BoundAxis.CPU,
    )
    peak_10 = _peak_workers(10, declaration)
    peak_100 = _peak_workers(100, declaration)
    print(f"declared ceiling: {declaration.ceiling} (bound axis: cpu)")
    print(f"peak live workers at 10 items:  {peak_10}")
    print(f"peak live workers at 100 items: {peak_100}")
    assert peak_10 <= declaration.ceiling, peak_10
    assert peak_100 <= declaration.ceiling, peak_100
    assert peak_100 == peak_10, "10x input raised the worker count"

    try:
        parse_fanout_config(
            {
                "judge_calls": {
                    "ceiling": 4,
                    "bound_axis": "rate_limit_cost",
                },
                "case_dispatch": {
                    "ceiling": 3,
                    "rationale": "CPU-bound scoring.",
                    "bound_axis": "cpu",
                },
            }
        )
    except FanOutError as exc:
        print(f"missing rationale refused before any case runs: {exc}")
    else:  # pragma: no cover - demo assertion
        raise AssertionError("a declaration without rationale was accepted")

    shared = FanOutCeiling(
        ceiling=4,
        rationale="One number for everything.",
        bound_axis=BoundAxis.CPU,
    )
    try:
        FanOutConfig(judge_calls=shared, case_dispatch=shared)
    except FanOutError as exc:
        print(f"single global ceiling refused: {exc}")
    else:  # pragma: no cover - demo assertion
        raise AssertionError("a single global ceiling was accepted")

    print("PASS: ceilings hold under 10x load; undeclared fan-out refused.")


if __name__ == "__main__":
    main()
