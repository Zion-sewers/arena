"""Demo for cold-start contamination control (arena#104).

A judge whose first 3 gradings after each (re)start are degraded:
the naive harness reports a suite mean biased low by startup, the
gated harness spends the degraded gradings on declared warmup
probes and reports the true steady-state mean, including across a
mid-run restart the keep-alive probe catches. A zero-warmup cold
run quarantines every case and reports no headline at all.
"""

from __future__ import annotations

from agenteval_bench.cold_start import (
    ColdStartPolicy,
    GradedCase,
    ServingState,
    render_gate_summary,
    run_cold_start_controlled,
)

STEADY = 0.9
DEGRADED = 0.3
COLD_GRADINGS = 3


class DegradingJudge:
    """First 3 gradings after each (re)start score DEGRADED."""

    def __init__(self) -> None:
        self.since_start = 0
        self.graded: list[str] = []

    def restart(self) -> None:
        self.since_start = 0

    def grade(self, prompt: str) -> float:
        self.graded.append(prompt)
        self.since_start += 1
        return DEGRADED if self.since_start <= COLD_GRADINGS else STEADY


def main() -> None:
    cases = [GradedCase(f"case-{i}", f"prompt {i}") for i in range(10)]

    naive_judge = DegradingJudge()
    naive_mean = sum(naive_judge.grade(c.prompt) for c in cases) / len(cases)
    print(f"naive harness mean: {naive_mean:.4f} (startup read as quality)")
    assert naive_mean < STEADY - 0.1

    judge = DegradingJudge()
    run = run_cold_start_controlled(
        cases, judge.grade, ColdStartPolicy(warmup_probes=COLD_GRADINGS)
    )
    print(render_gate_summary(run))
    assert run.headline_mean == STEADY
    assert run.manifest.quarantine_count == 0
    assert all(not r.case_id.startswith("warmup-probe") for r in run.records)

    # Mid-run restart: keep-alive fails at the batch boundary, the
    # gate re-warms, and the degraded gradings land on probes again.
    judge = DegradingJudge()
    boundaries = iter([True, False, True])

    def keep_alive() -> bool:
        alive = next(boundaries)
        if not alive:
            judge.restart()
        return alive

    run = run_cold_start_controlled(
        cases,
        judge.grade,
        ColdStartPolicy(warmup_probes=COLD_GRADINGS, batch_size=3),
        keep_alive=keep_alive,
    )
    print(render_gate_summary(run))
    assert run.headline_mean == STEADY
    assert len(run.manifest.restart_events) == 1
    assert run.manifest.warmup_probes_sent == 2 * COLD_GRADINGS

    # Zero declared warmup on a cold path: everything quarantined,
    # headline is None, never a fabricated zero.
    judge = DegradingJudge()
    run = run_cold_start_controlled(
        cases, judge.grade, ColdStartPolicy(warmup_probes=0)
    )
    print(render_gate_summary(run))
    assert run.headline_mean is None
    assert run.manifest.quarantine_count == len(cases)

    # A run that starts warm scores its first case: quarantine is
    # by serving state, never by position.
    judge = DegradingJudge()
    judge.since_start = COLD_GRADINGS
    run = run_cold_start_controlled(
        cases,
        judge.grade,
        ColdStartPolicy(warmup_probes=COLD_GRADINGS, initial_state=ServingState.WARM),
    )
    assert run.records[0].scored_in_headline
    assert run.headline_mean == STEADY
    print("cold-start demo: naive biased, gated steady, restart re-warmed")


if __name__ == "__main__":
    main()
