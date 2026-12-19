"""Dispatch-simulation demo (arena#76): balanced READY, concentrated
and view-disagreement BLOCKED. Run: python -m
agenteval_bench.dispatch_simulation_demo"""

from __future__ import annotations

from agenteval_bench.dispatch_simulation import (
    DispatchPolicy,
    parse_sample,
    simulate,
)


def _sample(counts: list[int]) -> dict[str, object]:
    tasks: list[dict[str, object]] = []
    tid = 0
    for center, count in enumerate(counts):
        for j in range(count):
            tid += 1
            view_a = [0.0] * len(counts)
            view_a[center] = 10.0
            view_a[(center + 1) % len(counts)] = 0.01 * j
            view_b = [0.0] * len(counts)
            view_b[(center * 3) % len(counts)] = 5.0
            view_b[center] = 0.02 * j
            tasks.append(
                {"id": f"t{tid}", "views": {"embed-a": view_a, "embed-b": view_b}}
            )
    return {"tasks": tasks}


def main() -> None:
    balanced = simulate(
        parse_sample(_sample([25] * 8)), DispatchPolicy(actors=8)
    )
    print(f"balanced 8 actors: {balanced.verdict} "
          f"(top-ceiling {[round(v.top_ceiling_share, 3) for v in balanced.views]})")
    assert balanced.verdict == "READY", balanced.reasons

    # The issue example shape: most work lands on two of eight actors.
    concentrated = simulate(
        parse_sample(_sample([90, 70, 15, 15, 15, 15, 15, 15])),
        DispatchPolicy(actors=8),
    )
    print(f"concentrated 8 actors: {concentrated.verdict}")
    for reason in concentrated.reasons:
        print(f"  reason: {reason}")
    assert concentrated.verdict == "BLOCKED"
    assert concentrated.reasons

    tasks: list[dict[str, object]] = []
    for i in range(80):
        view_a = [0.0] * 8
        view_a[i % 8] = 10.0
        view_b = [0.0] * 8
        view_b[0 if i < 60 else 1] = 10.0
        tasks.append({"id": str(i), "views": {"embed-a": view_a, "embed-b": view_b}})
    disagree = simulate(
        parse_sample({"tasks": tasks}), DispatchPolicy(actors=8)
    )
    print(f"view disagreement: {disagree.verdict} "
          f"disagreement={disagree.disagreement}")
    print(f"  {disagree.disagreement_detail}")
    assert disagree.verdict == "BLOCKED" and disagree.disagreement
    print("dispatch simulation demo OK")


if __name__ == "__main__":
    main()
