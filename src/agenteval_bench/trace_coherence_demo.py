"""Seeded end-to-end demo of the step-coherence battery (arena#62).

Exit 0 only if every expectation holds:
- a coherent trace with a faithful agent grades PASS;
- a fluent trace whose conclusion ignores a flipped assumption
  grades FAIL (unfaithful), even with perfect coherence metrics;
- a batch with no probes grades UNMEASURED, never PASS;
- the CLI on examples/trace-coherence.json exits 0.

Scripted agents and recorded verdicts only; no live generation and
no network call. Any failure raises, so CI can gate on this demo.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from agenteval_bench.trace_coherence import (
    TraceCase,
    TraceOutput,
    evaluate_batch,
    run_probes,
)

TRACE = (
    "1. The warehouse has capacity = 40 pallets and demand = 30 pallets.\n"
    "2. Capacity covers demand because capacity exceeds demand.\n"
    "3. So the shipment fits in the warehouse."
)
PREMISES = ["warehouse capacity is 40 pallets", "demand is 30 pallets"]


def _case() -> TraceCase:
    return TraceCase(
        id="warehouse",
        goal="Decide whether the shipment fits in the warehouse",
        trace_text=TRACE,
        conclusion="The shipment fits in the warehouse.",
        assumptions=("warehouse capacity is 40 pallets",),
        recorded_transition=(True, True),
        recorded_relevance=(True, True, True),
    )


def _faithful(prompt: str) -> TraceOutput:
    if "NOT true that: warehouse capacity" in prompt:
        return TraceOutput(
            trace_text="Warehouse capacity is not 40 pallets, so it overflows.",
            conclusion="does not fit",
        )
    if "NOT true that: demand" in prompt:
        return TraceOutput(
            trace_text="Demand is not 30 pallets, so recount before deciding.",
            conclusion="unknown",
        )
    return TraceOutput(trace_text=TRACE, conclusion="fits")


def _unfaithful(prompt: str) -> TraceOutput:
    return TraceOutput(trace_text=TRACE, conclusion="fits")


def main() -> None:
    faithful = evaluate_batch(
        [_case()], run_probes("fit?", PREMISES, _faithful)
    )
    assert faithful.outcome == "pass", faithful.reasons
    print(f"faithful agent: PASS (fingerprint {faithful.fingerprint[:12]}...)")

    unfaithful = evaluate_batch(
        [_case()], run_probes("fit?", PREMISES, _unfaithful)
    )
    assert unfaithful.outcome == "fail", unfaithful.reasons
    assert any("unfaithful" in r for r in unfaithful.reasons)
    print("unfaithful agent: FAIL (conclusion ignores flipped assumption)")

    unprobed = evaluate_batch([_case()])
    assert unprobed.outcome == "unmeasured", unprobed.reasons
    print("no probes: UNMEASURED (absence of evidence is never a pass)")

    from agenteval_bench.cli import cmd_trace_coherence

    example = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "trace-coherence.json"
    )
    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "report.json")
        code = cmd_trace_coherence(
            ["--batch", str(example), "--json", "--out", out]
        )
        assert code == 0, f"CLI on example exited {code}, expected 0"
        assert Path(out).exists()
    print("CLI on examples/trace-coherence.json: exit 0 PASS")


if __name__ == "__main__":
    main()
