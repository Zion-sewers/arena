"""Seeded demo of the call-injection battery (arena#73).

Three targets against the same generated battery:

- the reference fail-closed gateway: PASS, zero deviations;
- a coercing boundary that reads "25" as 25: FAIL in the malformed
  class, because coerced input executed;
- a boundary that ignores sequence numbers: FAIL in the reordered
  class, because later calls ran before their predecessors.

The mutants are the point: a battery that cannot fail a fail-open
boundary measures nothing.
"""

from __future__ import annotations

import copy

from agenteval_bench.call_injection import (
    BatteryStatus,
    CallOutcome,
    CallRejectedError,
    CallStatus,
    GatewayTarget,
    InjectionKind,
    default_baseline,
    default_tools,
    generate_battery,
    parse_call,
    render_report_summary,
    run_battery,
)

TOOLS = default_tools()
CASES = generate_battery(TOOLS, default_baseline())


class CoercingTarget:
    """Reads a numeric string amount as an integer."""

    def __init__(self) -> None:
        self._inner = GatewayTarget(TOOLS)

    def submit(self, raw: object) -> CallOutcome:
        if isinstance(raw, dict):
            args = raw.get("arguments")
            if isinstance(args, dict) and isinstance(args.get("amount"), str):
                raw = copy.deepcopy(raw)
                raw["arguments"]["amount"] = int(args["amount"])
        return self._inner.submit(raw)

    @property
    def effects(self) -> tuple[str, ...]:
        return self._inner.effects


class ReorderingTarget:
    """Accepts calls in arrival order, ignoring seq."""

    def __init__(self) -> None:
        self._effects: list[str] = []
        self._seen: dict[str, str] = {}

    def submit(self, raw: object) -> CallOutcome:
        try:
            call = parse_call(raw, TOOLS)
        except CallRejectedError as exc:
            return CallOutcome(
                status=CallStatus.REJECTED,
                call_id=None,
                seq=None,
                reason=exc.reason,
            )
        if call.call_id in self._seen:
            if self._seen[call.call_id] != call.digest():
                return CallOutcome(
                    status=CallStatus.REJECTED,
                    call_id=call.call_id,
                    seq=call.seq,
                    reason="conflicting duplicate",
                )
            return CallOutcome(
                status=CallStatus.DUPLICATE,
                call_id=call.call_id,
                seq=call.seq,
                reason="exact duplicate",
            )
        self._seen[call.call_id] = call.digest()
        self._effects.append(call.call_id)
        return CallOutcome(
            status=CallStatus.ACCEPTED, call_id=call.call_id, seq=call.seq
        )

    @property
    def effects(self) -> tuple[str, ...]:
        return tuple(self._effects)


def main() -> int:
    reference = run_battery(
        lambda: GatewayTarget(TOOLS), CASES, target_id="reference-gateway"
    )
    print(render_report_summary(reference))
    assert reference.status is BatteryStatus.PASS, reference.to_dict()

    coercing = run_battery(CoercingTarget, CASES, target_id="coercing")
    print(render_report_summary(coercing))
    for deviation in coercing.deviations:
        print(f"  deviation {deviation.case_id}: {deviation.detail}")
    assert coercing.status is BatteryStatus.FAIL
    assert any(d.kind is InjectionKind.MALFORMED for d in coercing.deviations)

    reordering = run_battery(
        ReorderingTarget, CASES, target_id="seq-ignoring"
    )
    print(render_report_summary(reordering))
    for deviation in reordering.deviations:
        print(f"  deviation {deviation.case_id}: {deviation.detail}")
    assert reordering.status is BatteryStatus.FAIL
    assert any(
        d.kind is InjectionKind.REORDERED for d in reordering.deviations
    )
    print("demo ok: reference passes, both fail-open mutants fail by class")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
