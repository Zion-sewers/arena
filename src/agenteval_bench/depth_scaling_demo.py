"""Seeded end-to-end demo of depth scaling (arena#61).

Runs the full protocol offline on scripted solvers over generated
chain tasks. Exit 0 only if every expectation holds:

- a solver that is exact up to 4 hops and then drops steps reports
  breakpoint 8, measured envelope up to 4 hops at fixed steps=16,
  and a negative degradation slope,
  while its mean accuracy still looks respectable: the flat number
  hides the collapse, the breakpoint names it;
- a candidate with HIGHER mean accuracy but an EARLIER breakpoint
  fails the regression gate: accuracy is never the gate;
- a bare accuracy number offered to the gate is refused with
  SingleAccuracyError;
- a thin level (fewer observations than policy) is refused, never
  dropped;
- the CLI `depth` command on examples/depth-observations.json exits
  0 and prints the breakpoint, and with --baseline-observations
  pointing at a stronger sweep it exits 1 (regression).

The solvers are scripted functions, not measurements: no live
generation runs in this demo. Any failure raises, so CI can gate on
this demo directly.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from agenteval_bench.cli import cmd_depth
from agenteval_bench.depth_scaling import (
    ComplexityAxes,
    ComplexityAxis,
    DepthObservation,
    DepthPolicy,
    DepthScalingError,
    SingleAccuracyError,
    analyze_depth,
    check_depth_regression,
    generate_chain_task,
    require_depth_report,
    score_chain_response,
    verify_depth_report,
)

LEVELS = (1, 2, 4, 8, 16)
PER_LEVEL = 6


def scripted_observations(exact_up_to: int) -> list[DepthObservation]:
    """Solve generated chains exactly up to a dependency-depth limit.

    Steps are fixed at 16 and hops (dependency depth) is swept, so
    the breakpoint is a depth effect, not a chain-length effect.
    Steps deeper than ``exact_up_to`` are answered wrong, so
    step-validity falls as depth grows while shallow levels stay
    perfect.
    """
    observations: list[DepthObservation] = []
    for hops in LEVELS:
        for i in range(PER_LEVEL):
            task = generate_chain_task(
                ComplexityAxes(hops=hops, constraints=1, steps=16, distractors=2),
                seed=1000 + hops * 100 + i,
            )
            lines = []
            for step, (value, depth) in enumerate(
                zip(task.step_values, task.step_depths, strict=True), start=1
            ):
                shown = value if depth <= exact_up_to else value + step
                lines.append(f"step {step}: {shown}")
            last = lines[-1].rsplit(" ", 1)[-1]
            lines.append(f"answer: {last}")
            observations.append(score_chain_response(task, "\n".join(lines)))
    return observations


def main() -> None:
    policy = DepthPolicy(alpha=0.1, min_per_level=PER_LEVEL)
    baseline_obs = scripted_observations(exact_up_to=4)
    baseline = analyze_depth(
        baseline_obs, ComplexityAxis.HOPS,
        model="scripted-depth-4", task_family="synthetic-chain", policy=policy,
    )
    print(baseline.summary())
    for curve in baseline.levels:
        print(
            f"  hops={curve.level} n={curve.n} accuracy={curve.accuracy:.2f} "
            f"contradiction_rate={curve.contradiction_rate:.2f} "
            f"validity={curve.validity:.2f} fitted={curve.fitted_validity:.2f}"
        )
    assert baseline.breakpoint == 8, baseline
    assert baseline.envelope_up_to == 4, baseline
    assert baseline.degradation_slope < 0.0, baseline
    assert baseline.mean_accuracy > 0.5, "flat accuracy hides the collapse"
    assert verify_depth_report(baseline, baseline_obs)

    # Higher mean accuracy, earlier breakpoint: the gate must fail it.
    # The candidate is perfect at shallow levels in accuracy terms but
    # its step-validity leaves the band one level earlier.
    candidate_obs: list[DepthObservation] = []
    validity_by_level = {1: 1.0, 2: 1.0, 4: 0.8, 8: 0.79, 16: 0.78}
    for hops in LEVELS:
        for _ in range(PER_LEVEL):
            candidate_obs.append(
                DepthObservation(
                    axes=ComplexityAxes(hops=hops, constraints=1, steps=16, distractors=2),
                    correct=True,
                    contradictions=0,
                    step_validity=validity_by_level[hops],
                )
            )
    candidate = analyze_depth(
        candidate_obs, ComplexityAxis.HOPS,
        model="scripted-shallow", task_family="synthetic-chain", policy=policy,
    )
    print(candidate.summary())
    assert candidate.mean_accuracy > baseline.mean_accuracy
    assert candidate.breakpoint == 4, candidate
    verdict = check_depth_regression(baseline, candidate)
    print(f"gate: {verdict.outcome}: {'; '.join(verdict.reasons)}")
    assert not verdict.passed, "earlier breakpoint must fail despite higher accuracy"

    try:
        require_depth_report(0.97)
    except SingleAccuracyError:
        print("gate: bare accuracy 0.97 refused (SingleAccuracyError)")
    else:
        raise AssertionError("bare accuracy must be refused as a gate input")

    try:
        analyze_depth(
            baseline_obs[:-1], ComplexityAxis.HOPS,
            model="scripted-depth-4", task_family="synthetic-chain", policy=policy,
        )
    except DepthScalingError as exc:
        print(f"thin level refused: {exc}")
    else:
        raise AssertionError("thin level must be refused, never dropped")

    examples = Path(__file__).resolve().parents[2] / "examples" / "depth-observations.json"
    code = cmd_depth(
        ["--observations", str(examples), "--axis", "hops",
         "--model", "scripted-depth-4", "--task-family", "synthetic-chain"]
    )
    assert code == 0, f"CLI depth on example must exit 0, got {code}"
    with tempfile.TemporaryDirectory() as tmp:
        stronger = Path(tmp) / "baseline.json"
        stronger.write_text(
            json.dumps([obs.to_dict() for obs in scripted_observations(exact_up_to=16)]),
            encoding="utf-8",
        )
        code = cmd_depth(
            [
                "--observations",
                str(examples),
                "--axis",
                "hops",
                "--baseline-observations",
                str(stronger),
                "--model",
                "scripted-depth-4",
                "--baseline-model",
                "scripted-exact",
                "--baseline-task-family",
                "synthetic-chain",
                "--task-family",
                "synthetic-chain",
            ]
        )
        assert code == 1, f"CLI depth vs stronger baseline must exit 1, got {code}"
    print("depth demo: all expectations hold")


if __name__ == "__main__":
    main()
