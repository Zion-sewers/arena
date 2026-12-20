"""Pre-run bounded fan-out launcher (arena#90).

Audits a fan-out plan and the source tree before launching the
harness command. A failing plan or an undeclared executor site stops
the launch: the command never runs. This is the gate in front of a
real eval run, not an opt-in library call.

Usage:
    python tools/bounded_launch.py --plan examples/bounded-fanout-plan.json \
        --source-root src -- agenteval-bench run --suite examples/support-agent.yaml

Exit codes: 0 command ran and exited 0; 1 gate refused the launch;
otherwise the command's own exit code.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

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
        prog="bounded-launch",
        description="Audit the fan-out plan, then launch the harness command.",
    )
    parser.add_argument("--plan", required=True, help="path to the plan JSON config")
    parser.add_argument(
        "--source-root",
        default=str(ROOT / "src"),
        help="source tree scanned for undeclared executor sites",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command after -- is required")

    try:
        plan = plan_from_json(Path(args.plan).read_text(encoding="utf-8"))
    except (OSError, BoundedFanoutError) as exc:
        print(f"bounded-launch: refusing to launch: {exc}", file=sys.stderr)
        return 1
    report = audit_plan(plan)
    print(render_summary(report), flush=True)
    site_findings = audit_source_tree(plan, Path(args.source_root))
    for finding in site_findings:
        print(f"  [{finding.kind.value}] {finding.subject}: {finding.detail}")
    if report.verdict is not Verdict.PASS or site_findings:
        print(
            "bounded-launch: refusing to launch; fix the fan-out "
            "declarations first",
            file=sys.stderr,
        )
        return 1
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
