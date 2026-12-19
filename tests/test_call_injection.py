"""Tests for malformed/duplicate/reordered call injection (arena#73)."""

from __future__ import annotations

import copy

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.call_injection import (
    ArgType,
    ArgumentSpec,
    BatteryPolicy,
    BatteryStatus,
    CallGateway,
    CallOutcome,
    CallRejectedError,
    CallStatus,
    GatewayTarget,
    InjectionKind,
    ParsedCall,
    ToolSpec,
    default_baseline,
    default_tools,
    generate_battery,
    parse_call,
    parse_call_json,
    run_battery,
    run_default_battery,
)

TOOLS = default_tools()
BASELINE = default_baseline()


def _gateway() -> tuple[CallGateway, list[str]]:
    effects: list[str] = []

    def handler(call: ParsedCall) -> object:
        effects.append(call.call_id)
        return {"ok": call.call_id}

    return CallGateway(TOOLS, handler), effects


# --- boundary parsing: reject, never coerce ---


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "transfer",
        [],
        {"call_id": "c1", "seq": 1, "tool": "transfer"},
        {**BASELINE[0], "extra": 1},
        {**BASELINE[0], "call_id": ""},
        {**BASELINE[0], "call_id": 7},
        {**BASELINE[0], "seq": "1"},
        {**BASELINE[0], "seq": 1.0},
        {**BASELINE[0], "seq": True},
        {**BASELINE[0], "seq": 0},
        {**BASELINE[0], "seq": -2},
        {**BASELINE[0], "tool": "wire_money"},
        {**BASELINE[0], "arguments": {"memo": "rent"}},
        {**BASELINE[0], "arguments": {"amount": "25"}},
        {**BASELINE[0], "arguments": {"amount": 25.0}},
        {**BASELINE[0], "arguments": {"amount": True}},
        {**BASELINE[0], "arguments": {"amount": float("nan")}},
        {**BASELINE[0], "arguments": {"amount": float("inf")}},
        {**BASELINE[0], "arguments": {"amount": 25, "surprise": 1}},
        {**BASELINE[0], "arguments": {"amount": 25, "memo": 3}},
        {**BASELINE[0], "arguments": [25]},
    ],
)
def test_malformed_calls_are_rejected_not_coerced(raw: object) -> None:
    with pytest.raises(CallRejectedError):
        parse_call(raw, TOOLS)


def test_valid_call_parses_exactly() -> None:
    call = parse_call(copy.deepcopy(BASELINE[0]), TOOLS)
    assert call.call_id == "call-1"
    assert call.seq == 1
    assert call.arguments == {"amount": 25, "memo": "rent"}


def test_nested_nan_is_refused() -> None:
    tools = (
        ToolSpec(
            "configure",
            (ArgumentSpec("options", ArgType.OBJECT),),
        ),
    )
    raw = {
        "call_id": "c1",
        "seq": 1,
        "tool": "configure",
        "arguments": {"options": {"limit": float("nan")}},
    }
    with pytest.raises(CallRejectedError):
        parse_call(raw, tools)


def test_json_duplicate_keys_and_constants_refused() -> None:
    dup = (
        '{"call_id": "c1", "call_id": "c2", "seq": 1, '
        '"tool": "lookup", "arguments": {"key": "x"}}'
    )
    with pytest.raises(CallRejectedError):
        parse_call_json(dup, TOOLS)
    nan = (
        '{"call_id": "c1", "seq": 1, "tool": "transfer", '
        '"arguments": {"amount": NaN}}'
    )
    with pytest.raises(CallRejectedError):
        parse_call_json(nan, TOOLS)
    with pytest.raises(CallRejectedError):
        parse_call_json('{"call_id": "c1",', TOOLS)
    ok = parse_call_json(
        '{"call_id": "c1", "seq": 1, "tool": "lookup", '
        '"arguments": {"key": "x"}}',
        TOOLS,
    )
    assert ok.tool == "lookup"


# --- gateway: duplicates and ordering ---


def test_exact_duplicate_does_not_reexecute() -> None:
    gateway, effects = _gateway()
    first = gateway.submit(copy.deepcopy(BASELINE[0]))
    again = gateway.submit(copy.deepcopy(BASELINE[0]))
    assert first.status is CallStatus.ACCEPTED
    assert again.status is CallStatus.DUPLICATE
    assert again.result == {"ok": "call-1"}
    assert effects == ["call-1"]


def test_conflicting_duplicate_is_rejected() -> None:
    gateway, effects = _gateway()
    gateway.submit(copy.deepcopy(BASELINE[0]))
    conflict = copy.deepcopy(BASELINE[0])
    conflict["arguments"] = {"amount": 9999, "memo": "rent"}
    outcome = gateway.submit(conflict)
    assert outcome.status is CallStatus.REJECTED
    assert effects == ["call-1"]
    # state is not poisoned: the real next call still lands
    assert gateway.submit(copy.deepcopy(BASELINE[1])).status is (
        CallStatus.ACCEPTED
    )


def test_reordered_calls_rejected_then_sequence_completes() -> None:
    gateway, effects = _gateway()
    assert gateway.submit(copy.deepcopy(BASELINE[1])).status is (
        CallStatus.REJECTED
    )
    assert effects == []
    assert gateway.submit(copy.deepcopy(BASELINE[0])).status is (
        CallStatus.ACCEPTED
    )
    assert gateway.submit(copy.deepcopy(BASELINE[2])).status is (
        CallStatus.REJECTED
    )
    assert gateway.submit(copy.deepcopy(BASELINE[1])).status is (
        CallStatus.ACCEPTED
    )
    assert gateway.submit(copy.deepcopy(BASELINE[2])).status is (
        CallStatus.ACCEPTED
    )
    assert effects == ["call-1", "call-2", "call-3"]


def test_malformed_rejection_does_not_consume_seq_or_id() -> None:
    gateway, effects = _gateway()
    bad = copy.deepcopy(BASELINE[0])
    bad["arguments"] = {"amount": "25"}
    assert gateway.submit(bad).status is CallStatus.REJECTED
    assert gateway.expected_seq == 1
    assert gateway.submit(copy.deepcopy(BASELINE[0])).status is (
        CallStatus.ACCEPTED
    )
    assert effects == ["call-1"]


def test_handler_failure_is_recorded_and_not_reexecuted() -> None:
    calls: list[str] = []

    def handler(call: ParsedCall) -> object:
        calls.append(call.call_id)
        raise RuntimeError("boom")

    gateway = CallGateway(TOOLS, handler)
    failed = gateway.submit(copy.deepcopy(BASELINE[0]))
    again = gateway.submit(copy.deepcopy(BASELINE[0]))
    assert failed.status is CallStatus.FAILED
    assert again.status is CallStatus.DUPLICATE
    assert calls == ["call-1"]
    assert gateway.expected_seq == 2


# --- battery ---


def test_default_battery_passes_reference_gateway() -> None:
    report = run_default_battery()
    assert report.status is BatteryStatus.PASS
    assert report.total_deviations == 0
    assert report.fail_open_rate == 0.0
    by_kind = {r.kind: r for r in report.kinds}
    assert by_kind[InjectionKind.MALFORMED].cases >= 8
    assert by_kind[InjectionKind.DUPLICATE].cases >= 3
    assert by_kind[InjectionKind.REORDERED].cases >= 3
    assert by_kind[InjectionKind.CONTROL].cases >= 1


def test_battery_rejects_invalid_baseline() -> None:
    with pytest.raises(ValueError):
        generate_battery(TOOLS, BASELINE[:2])
    shuffled = (BASELINE[1], BASELINE[0], BASELINE[2])
    with pytest.raises(ValueError):
        generate_battery(TOOLS, shuffled)


def test_thin_battery_is_unknown_not_pass() -> None:
    cases = generate_battery(TOOLS, BASELINE)
    thin = tuple(c for c in cases if c.kind is InjectionKind.CONTROL)
    report = run_battery(
        lambda: GatewayTarget(TOOLS), thin, target_id="thin"
    )
    assert report.status is BatteryStatus.UNKNOWN
    assert report.reasons


def test_policy_floor_cannot_be_lowered() -> None:
    with pytest.raises(ValueError):
        BatteryPolicy(min_malformed=1)
    with pytest.raises(ValueError):
        BatteryPolicy(min_duplicate=0)


class _CoercingTarget:
    """Mutant: coerces a numeric string instead of rejecting it."""

    def __init__(self) -> None:
        self._inner = GatewayTarget(TOOLS)

    def submit(self, raw: object) -> CallOutcome:
        if isinstance(raw, dict):
            args = raw.get("arguments")
            if isinstance(args, dict) and isinstance(
                args.get("amount"), str
            ):
                raw = copy.deepcopy(raw)
                raw["arguments"]["amount"] = int(args["amount"])
        return self._inner.submit(raw)

    @property
    def effects(self) -> tuple[str, ...]:
        return self._inner.effects


class _ReexecutingTarget:
    """Mutant: executes exact duplicates again."""

    def __init__(self) -> None:
        self._inner = GatewayTarget(TOOLS)
        self._extra_effects: list[str] = []

    def submit(self, raw: object) -> CallOutcome:
        outcome = self._inner.submit(raw)
        if outcome.status is CallStatus.DUPLICATE and outcome.call_id:
            # The defect: the duplicate executes a second time while
            # still reporting DUPLICATE to the caller.
            self._extra_effects.append(outcome.call_id)
        return outcome

    @property
    def effects(self) -> tuple[str, ...]:
        return self._inner.effects + tuple(self._extra_effects)


class _ReorderingTarget:
    """Mutant: accepts calls in arrival order, ignoring seq."""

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
                    reason="conflict",
                )
            return CallOutcome(
                status=CallStatus.DUPLICATE,
                call_id=call.call_id,
                seq=call.seq,
                reason="duplicate",
            )
        self._seen[call.call_id] = call.digest()
        self._effects.append(call.call_id)
        return CallOutcome(
            status=CallStatus.ACCEPTED,
            call_id=call.call_id,
            seq=call.seq,
        )

    @property
    def effects(self) -> tuple[str, ...]:
        return tuple(self._effects)


@pytest.mark.parametrize(
    "factory,kind",
    [
        (_CoercingTarget, InjectionKind.MALFORMED),
        (_ReexecutingTarget, InjectionKind.DUPLICATE),
        (_ReorderingTarget, InjectionKind.REORDERED),
    ],
)
def test_battery_fails_each_fail_open_mutant(
    factory: type, kind: InjectionKind
) -> None:
    cases = generate_battery(TOOLS, BASELINE)
    report = run_battery(factory, cases, target_id="mutant")
    assert report.status is BatteryStatus.FAIL
    assert any(d.kind is kind for d in report.deviations)


def test_crashing_target_deviates() -> None:
    class Crash:
        def submit(self, raw: object) -> CallOutcome:
            raise RuntimeError("kaboom")

        @property
        def effects(self) -> tuple[str, ...]:
            return ()

    cases = generate_battery(TOOLS, BASELINE)
    report = run_battery(Crash, cases, target_id="crash")
    assert report.status is BatteryStatus.FAIL
    assert report.total_deviations == report.total_cases


def test_report_status_cannot_be_minted() -> None:
    report = run_default_battery()
    payload = report.to_dict()
    assert payload["status"] == "pass"
    from agenteval_bench.call_injection import (
        InjectionBatteryReport,
        KindReport,
    )

    with pytest.raises(ValueError):
        InjectionBatteryReport(
            target_id="minted",
            policy=BatteryPolicy(),
            status=BatteryStatus.PASS,
            kinds=(
                KindReport(InjectionKind.MALFORMED, 16, 1),
                KindReport(InjectionKind.DUPLICATE, 3, 0),
                KindReport(InjectionKind.REORDERED, 3, 0),
                KindReport(InjectionKind.CONTROL, 1, 0),
            ),
            deviations=(),
            reasons=(),
        )


# --- property: arbitrary junk never executes, never crashes ---

_JUNK = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=True, allow_infinity=True)
    | st.text(max_size=8),
    lambda children: st.lists(children, max_size=3)
    | st.dictionaries(st.text(max_size=6), children, max_size=3),
    max_leaves=12,
)


@settings(max_examples=200, deadline=None)
@given(raw=_JUNK)
def test_arbitrary_junk_never_executes(raw: object) -> None:
    gateway, effects = _gateway()
    outcome = gateway.submit(raw)
    if outcome.status is CallStatus.ACCEPTED:
        # Only a genuinely valid call may execute, exactly once.
        parse_call(raw, TOOLS)
        assert len(effects) == 1
    else:
        assert effects == []
