"""CLI for the generalization guarantee gate (arena#54).

Usage:
    python -m agenteval_bench.generalization_cli REGISTRY.json \\
        --distribution DEPLOYMENT_DISTRIBUTION [--json] \\
        [--inventory INVENTORY.json]

Exit codes: 0 = gate passed (every learned component carries a
verified bound on the named distribution); 2 = gate failed (at least
one UNVERIFIED component, named in the report); 1 = unusable registry
or inventory. ``--inventory`` is a JSON object mapping every shipped
component id to its kind (``router`` / ``judge`` / ``scorer``); with
it, omission and relabelling are refused too (see
:func:`agenteval_bench.generalization.audit_inventory`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from agenteval_bench.generalization import (
    AuditReport,
    ComponentKind,
    audit_components,
    audit_inventory,
    components_from_json,
)


def _load_inventory(text: str) -> dict[str, ComponentKind]:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise TypeError("inventory must be a JSON object mapping id to kind")
    inventory: dict[str, ComponentKind] = {}
    for key, value in data.items():
        if value not in ("router", "judge", "scorer"):
            raise ValueError(f"inventory kind for {key!r} must be router/judge/scorer")
        inventory[str(key)] = cast(ComponentKind, value)
    return inventory


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="generalization_cli",
        description="Audit learned components for generalization bounds.",
    )
    parser.add_argument("registry", help="component registry JSON file")
    parser.add_argument(
        "--distribution",
        required=True,
        help="deployment distribution the bounds must cover",
    )
    parser.add_argument(
        "--inventory",
        default=None,
        help="JSON object mapping shipped component id to kind",
    )
    parser.add_argument("--json", action="store_true", help="emit the report as JSON")
    args = parser.parse_args(argv)

    try:
        components = components_from_json(
            Path(args.registry).read_text(encoding="utf-8")
        )
        report: AuditReport
        if args.inventory is not None:
            inventory = _load_inventory(
                Path(args.inventory).read_text(encoding="utf-8")
            )
            report = audit_inventory(components, inventory, args.distribution)
        else:
            report = audit_components(components, args.distribution)
    except (OSError, ValueError, TypeError) as exc:
        print(f"unusable registry: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        for result in report.results:
            bound = (
                f" bound={result.bound_value:.4f}"
                if result.bound_value is not None
                else ""
            )
            print(f"{result.status:15s} {result.component_id} ({result.kind}){bound}")
            for reason in result.reasons:
                print(f"                - {reason}")
        for note in report.notes:
            print(f"note: {note}")
        print(f"gate_passed: {report.gate_passed}")
    return 0 if report.gate_passed else 2


if __name__ == "__main__":
    sys.exit(main())
