"""Demo: dream-state replay with drift taxonomy (issue #71).

Run: PYTHONPATH=src python -m agenteval_bench.dream_replay_demo
Exits non-zero unless the recorded case closes and audits clean, and
the same case with one classification dropped stays OPEN.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from agenteval_bench.dream_replay import (
    DreamVerdict,
    audit_dream,
    dream_case_from_json,
    run_dream_case,
)


def main() -> int:
    example = Path(__file__).resolve().parents[2] / "examples" / "dream-replay.json"
    case = dream_case_from_json(example.read_text(encoding="utf-8"))
    report = run_dream_case(case)
    print(
        f"dream replay: {report.verdict.value} sampled={report.sampled} "
        f"of population={report.population_size} census={report.census}"
    )
    for diff in report.diffs:
        kind = diff.classification.kind.value if diff.classification else "-"
        cause = diff.classification.cause_key if diff.classification else "-"
        print(f"{diff.answer_id} agent={diff.agent_id} agreed={diff.agreed} "
              f"kind={kind} cause={cause}")
    print(f"systemic causes: {list(report.systemic_causes)}")
    print(f"dream_disagreement_rate: {report.disagreement_rate:.4f}")
    audit = audit_dream(case, report)
    print(f"audit ok: {audit.ok} findings={list(audit.findings)}")
    print("note: classifications and evidence are self-attested")

    # Negative control: drop one classification and the report must
    # refuse to close, naming the unclassified diff.
    stripped = replace(case, classifications=case.classifications[1:])
    open_report = run_dream_case(stripped)
    print(f"without one classification: {open_report.verdict.value} "
          f"unclassified={list(open_report.unclassified_ids)}")

    ok = (
        report.verdict is DreamVerdict.CLOSED
        and audit.ok
        and open_report.verdict is DreamVerdict.OPEN
        and len(open_report.unclassified_ids) == 1
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
