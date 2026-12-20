"""CLI: audit a bounded fan-out plan config before a run (arena#90).

Usage:
    python -m agenteval_bench.bounded_fanout_cli --plan plan.json

Exit codes: 0 plan passes, 1 plan fails the audit, 2 config unreadable
or malformed. Intended as a pre-run gate in CI or a harness launcher:
a failing plan stops the run before any case executes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agenteval_bench.bounded_fanout import (
    BoundedFanoutError,
    Verdict,
    audit_plan,
    plan_from_json,
    render_summary,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bounded-fanout",
        description="Audit a fan-out plan: every parallel fan-out point "
        "declares a ceiling, a bound axis, and a rationale.",
    )
    parser.add_argument("--plan", required=True, help="path to the plan JSON config")
    args = parser.parse_args(argv)

    try:
        text = Path(args.plan).read_text(encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot read plan config: {exc}", file=sys.stderr)
        return 2
    try:
        plan = plan_from_json(text)
    except BoundedFanoutError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = audit_plan(plan)
    print(render_summary(report))
    return 0 if report.verdict is Verdict.PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
