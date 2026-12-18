"""Demo: conversational signals mined into eval gate inputs (issue #60).

Run: PYTHONPATH=src python -m agenteval_bench.conversational_signals_demo
Exits non-zero if the extraction audit fails (dropped edit, unmapped kind).
"""

from __future__ import annotations

import sys
from pathlib import Path

from agenteval_bench.conversational_signals import (
    audit_extraction,
    conversations_from_json,
    extract_signals,
    segment_counts,
    to_eval_inputs,
)


def main() -> int:
    example = Path(__file__).resolve().parents[2] / "examples" / "conversations.json"
    conversations = conversations_from_json(example.read_text(encoding="utf-8"))
    result = extract_signals(conversations)
    for event in result.events:
        cluster = f" [{event.cluster.value}]" if event.cluster else ""
        print(f"{event.kind.value}{cluster} {event.conversation_id} turn {event.turn_index}")
    for pair in result.preference_pairs:
        print(f"preference pair: losing={pair.losing!r} winning={pair.winning!r}")
    for gate_input in to_eval_inputs(result):
        print(
            f"{gate_input.gate_input}: count={gate_input.event_count} "
            f"rate={gate_input.rate_per_conversation:.2f} "
            f"policy={gate_input.check_policy.value} "
            f"gate={gate_input.can_trigger_gate}"
        )
    report = segment_counts(conversations, result)
    print(f"segmentation complete: {report.complete} by_release={dict(report.by_release)}")
    audit = audit_extraction(conversations, result)
    print(f"audit ok: {audit.ok} findings={list(audit.findings)}")
    return 0 if audit.ok and report.complete else 1


if __name__ == "__main__":
    sys.exit(main())
