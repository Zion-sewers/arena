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
    audit_source_tree,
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
    parser.add_argument(
        "--source-root",
        default=None,
        help="also fail on executor sites under this tree that the plan "
        "does not declare",
    )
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
    ok = report.verdict is Verdict.PASS
    if args.source_root is not None:
        site_findings = audit_source_tree(plan, Path(args.source_root))
        for finding in site_findings:
            print(f"  [{finding.kind.value}] {finding.subject}: {finding.detail}")
        if site_findings:
            ok = False
        else:
            print(f"source tree {args.source_root}: every executor site declared")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
