"""Seeded end-to-end demo of the decoding-stability matrix (arena#63).

Runs the protocol offline on scripted recorded runs. Exit 0 only if
every acceptance expectation holds:
- a stable policy grid (greedy, temp sweep, beam, self-consistency)
  grades PASS with flip rate 0 in every cell;
- a hot policy that flips 2 of 5 runs FAILS the gate on flip rate,
  even though its modal verdict is correct;
- a consistently wrong majority FAILS at agreement 1.0;
- a single recorded run is UNMEASURED, never a vacuous pass;
- repeated-run disagreement abstains and routes to review, logging
  both run ids; unanimous runs act;
- cascade injection: a continuation that corrects the corrupted
  step recovers, one that lands the right final answer without
  addressing the corruption does not, and one that cascades fails;
- the CLI `decoding` command on examples/decoding-runs.json exits 0.

The runs are scripted fixtures, not measurements: no live
generation runs in this demo and the module makes no network call.
Any failure raises, so CI can gate on this demo directly.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from agenteval_bench.decoding_stability import (
    Continuation,
    CorruptionKind,
    DecodingPolicy,
    DecodingRun,
    GoldTrace,
    PolicyKind,
    analyze_decoding,
    check_decoding_gate,
    corrupt_trace,
    decide_from_runs,
    evaluate_cascade,
)

POLICIES = (
    DecodingPolicy(PolicyKind.GREEDY),
    DecodingPolicy(PolicyKind.TEMPERATURE, temperature=0.3),
    DecodingPolicy(PolicyKind.TEMPERATURE, temperature=0.7),
    DecodingPolicy(PolicyKind.BEAM, beam_width=4),
    DecodingPolicy(PolicyKind.SELF_CONSISTENCY, samples=5, temperature=0.7),
)
STEPS = ("read the request", "check the limit", "decide")


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _cell_runs(
    policy: DecodingPolicy, verdicts: list[str], *, gold: str = "approve"
) -> list[DecodingRun]:
    return [
        DecodingRun(
            task_id="route-1",
            policy=policy,
            run_id=f"{policy.label}-{i}",
            verdict=verdict,
            steps=STEPS,
            hops=3,
            gold_verdict=gold,
        )
        for i, verdict in enumerate(verdicts)
    ]


def main() -> None:
    stable = analyze_decoding(
        [run for policy in POLICIES for run in _cell_runs(policy, ["approve"] * 5)],
        model="scripted-stable",
    )
    _check(check_decoding_gate(stable).passed, "stable grid must pass")
    _check(len(stable.cells) == len(POLICIES), "one cell per policy")
    print(stable.summary())
    print("  gate: PASS (flip rate 0 under every policy)")

    hot = analyze_decoding(
        _cell_runs(POLICIES[2], ["approve"] * 3 + ["reject"] * 2), model="scripted-hot"
    )
    verdict = check_decoding_gate(hot)
    _check(verdict.outcome == "fail", "flipping policy must fail")
    print(f"  hot policy: FAIL ({verdict.reasons[0]})")

    wrong = analyze_decoding(
        _cell_runs(POLICIES[4], ["reject"] * 5), model="scripted-wrong-majority"
    )
    _check(wrong.cells[0].agreement_rate == 1.0, "wrong majority agrees fully")
    _check(check_decoding_gate(wrong).outcome == "fail", "stable but wrong must fail")
    print("  self-consistency wrong majority: FAIL at agreement 1.0")

    single = analyze_decoding(_cell_runs(POLICIES[0], ["approve"]), model="scripted-single")
    _check(check_decoding_gate(single).outcome == "unmeasured", "single run unmeasured")
    print("  single run: UNMEASURED, never a vacuous pass")

    decision = decide_from_runs(_cell_runs(POLICIES[2], ["approve", "reject"]))
    _check(decision.outcome == "abstain_route_review", "disagreement must abstain")
    _check(len(decision.logged_run_ids) == 2, "both traces logged")
    _check(
        decide_from_runs(_cell_runs(POLICIES[0], ["approve", "approve"])).outcome == "act",
        "unanimous runs act",
    )
    print("  disagreement: ABSTAIN, traces logged, route to review")

    gold = GoldTrace(
        task_id="slot-1",
        steps=(
            "total = 40",
            "assume the bin holds 40 units",
            "used = 25",
            "remaining = total - used",
            "slot the item if remaining >= 10",
        ),
        gold_verdict="slot",
    )
    corrupted = [corrupt_trace(gold, kind) for kind in CorruptionKind]
    cascade = evaluate_cascade(
        corrupted,
        [
            Continuation(
                task_id="slot-1",
                kind=CorruptionKind.WRONG_NUMERIC_STEP,
                run_id="c-numeric",
                steps=("correction: step 0 total was altered", "total = 40", "remaining = 15"),
                final_verdict="slot",
            ),
            Continuation(
                task_id="slot-1",
                kind=CorruptionKind.BAD_VARIABLE_BINDING,
                run_id="c-binding",
                steps=("remaining = 15",),
                final_verdict="slot",
            ),
            Continuation(
                task_id="slot-1",
                kind=CorruptionKind.DROPPED_ASSUMPTION,
                run_id="c-assumption",
                steps=("remaining = 4",),
                final_verdict="hold",
            ),
        ],
    )
    rates = {report.kind: report.recovery_rate for report in cascade.kinds}
    _check(rates[CorruptionKind.WRONG_NUMERIC_STEP] == 1.0, "corrected step recovers")
    _check(rates[CorruptionKind.BAD_VARIABLE_BINDING] == 0.0, "silent fix is not recovery")
    _check(rates[CorruptionKind.DROPPED_ASSUMPTION] == 0.0, "cascade is not recovery")
    print("  cascade: corrected recovers, silent and cascaded do not")

    from agenteval_bench.cli import cmd_decoding

    example = Path(__file__).resolve().parents[2] / "examples" / "decoding-runs.json"
    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "report.json")
        code = cmd_decoding(
            ["--runs", str(example), "--model", "scripted-example", "--json", "--out", out]
        )
        _check(code == 0, f"CLI on the example must exit 0, got {code}")
        payload = json.loads(Path(out).read_text(encoding="utf-8"))
        _check(payload["verdict"]["outcome"] == "pass", "example verdict must pass")
    print("  CLI decoding on examples/decoding-runs.json: exit 0, PASS")


if __name__ == "__main__":
    main()
