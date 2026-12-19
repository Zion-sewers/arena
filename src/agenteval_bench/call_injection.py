"""Malformed/duplicate/reordered call injection: fail-closed gate (arena#73).

A tool/API call boundary has three classic fail-open holes:

* malformed input is coerced into something executable (``"3"`` read
  as ``3``, ``true`` read as ``1``, a missing field defaulted, an
  unknown field ignored, a duplicate JSON key silently overwritten);
* an exact duplicate is executed twice, so a retried payment or
  write lands twice;
* a reordered sequence is executed in arrival order, so a later call
  runs before the call it depends on.

This module is both sides of the check, because the repo had no
call boundary to inject into:

* ``CallGateway`` is the reference fail-closed boundary. Boundary
  parsing is strict and total: the envelope is exactly
  ``{call_id, seq, tool, arguments}``, argument types match the
  declared tool spec exactly (bool is not int, float is not int,
  string is not number, NaN/infinity are refused, unknown and
  missing arguments are refused), and nothing is coerced, defaulted,
  or dropped. A malformed call is REJECTED with no effect and no
  state change, so the corrected call can still land.
* Idempotency is by ``call_id`` plus a canonical digest of the whole
  parsed call. An exact duplicate returns the recorded outcome
  without re-executing the handler. The same ``call_id`` with a
  different payload is a conflict and is REJECTED: an idempotency
  key must never be reusable for a different effect. The id and the
  sequence number are consumed before the handler runs, so a handler
  failure is recorded as FAILED and a duplicate of it does not
  re-execute either; whether the effect landed is then the caller's
  reconciliation problem, never a silent second execution.
* Ordering is a strict sequence: ``seq`` must equal the next
  expected sequence number. A future call (gap), a past sequence
  number under a new ``call_id``, and a swapped pair are all
  REJECTED with no effect and no state change, so the missing call
  can still arrive and the sequence can still complete. There is no
  buffering-and-reordering mode: silently repairing order would hide
  exactly the producer bug the sequence number exists to expose.
* ``generate_battery`` builds the injection battery from a valid
  baseline sequence: malformed variants (each followed by the valid
  call it tried to displace, proving the rejection did not poison
  state), exact and conflicting duplicates, and reordered sequences
  (each followed by the in-order completion). Every case carries a
  defined fail-closed expectation: the exact outcome status of every
  step and the exact list of executed effects.
* ``run_battery`` grades any target with the same shape (``submit``
  plus an ``effects`` log of executed call ids) against those
  expectations. Deviations are observed, never asserted: a target
  that coerces, re-executes, or accepts out of order produces
  deviations in the named class and the report status is FAIL. A
  battery too thin in any class is UNKNOWN, not a pass. The report
  recomputes its status from its counts at construction, so PASS
  cannot be hand-minted.

Fail-open on any class is a gate failure, not a warning: one
deviation fails the battery.

Everything is stdlib-only and deterministic; there is no model call
and no network. Declared limits: the gateway is single-session and
in-memory (a durable idempotency ledger is the production form of
the same contract); argument specs are flat typed fields, nested
schemas are the caller's parser behind this boundary; the battery
measures the boundary it is pointed at, not the handler's own
correctness.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


class ArgType(str, Enum):
    """Declared argument types. Matching is exact, never coercive."""

    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    OBJECT = "object"
    ARRAY = "array"


class CallStatus(str, Enum):
    """Outcome of one submitted call."""

    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    REJECTED = "rejected"
    FAILED = "failed"


class InjectionKind(str, Enum):
    """The classes the battery must cover, plus the valid control."""

    MALFORMED = "malformed"
    DUPLICATE = "duplicate"
    REORDERED = "reordered"
    CONTROL = "control"


class BatteryStatus(str, Enum):
    """PASS: every class measured, zero deviations. FAIL: at least
    one observed fail-open deviation. UNKNOWN: a class is below its
    floor, so the battery did not measure enough to pass anything."""

    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class CallRejectedError(ValueError):
    """Boundary parsing refused a call; ``reason`` names the defect."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _require_non_empty(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    return value


def _type_matches(value: object, arg_type: ArgType) -> bool:
    if arg_type is ArgType.STRING:
        return isinstance(value, str)
    if arg_type is ArgType.BOOLEAN:
        return isinstance(value, bool)
    if arg_type is ArgType.INTEGER:
        return isinstance(value, int) and not isinstance(value, bool)
    if arg_type is ArgType.NUMBER:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    if arg_type is ArgType.OBJECT:
        return isinstance(value, Mapping) and all(
            isinstance(k, str) for k in value
        )
    if arg_type is ArgType.ARRAY:
        return isinstance(value, (list, tuple))
    raise AssertionError(f"unhandled ArgType {arg_type!r}")


def _require_json_value(value: object, what: str) -> None:
    """Nested values must be plain JSON data with finite numbers, so
    a NaN buried in an object argument cannot slip past the typed
    top level."""
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CallRejectedError(f"{what} must be finite, got {value!r}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CallRejectedError(f"{what} has a non-string key {key!r}")
            _require_json_value(item, f"{what}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _require_json_value(item, f"{what}[{index}]")
        return
    raise CallRejectedError(
        f"{what} must be JSON data, got {type(value).__name__}"
    )


@dataclass(frozen=True)
class ArgumentSpec:
    """One declared argument of a tool."""

    name: str
    arg_type: ArgType
    required: bool = True

    def __post_init__(self) -> None:
        _require_non_empty(self.name, "argument name")
        if not isinstance(self.arg_type, ArgType):
            raise TypeError("arg_type must be an ArgType")
        if not isinstance(self.required, bool):
            raise TypeError("required must be a bool")


@dataclass(frozen=True)
class ToolSpec:
    """A tool the boundary will accept calls for, with typed args."""

    name: str
    arguments: tuple[ArgumentSpec, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty(self.name, "tool name")
        if not isinstance(self.arguments, tuple):
            raise TypeError("arguments must be a tuple of ArgumentSpec")
        names: list[str] = []
        for spec in self.arguments:
            if not isinstance(spec, ArgumentSpec):
                raise TypeError(f"arguments must be ArgumentSpec, got {spec!r}")
            names.append(spec.name)
        if len(set(names)) != len(names):
            raise ValueError(f"tool {self.name!r} declares duplicate arguments")


@dataclass(frozen=True)
class ParsedCall:
    """A call that survived strict boundary parsing."""

    call_id: str
    seq: int
    tool: str
    arguments: Mapping[str, object]

    def digest(self) -> str:
        """Canonical digest of the whole call, for idempotency."""
        payload = {
            "call_id": self.call_id,
            "seq": self.seq,
            "tool": self.tool,
            "arguments": _plain(self.arguments),
        }
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


_ENVELOPE_KEYS = {"call_id", "seq", "tool", "arguments"}


def parse_call(raw: object, tools: Sequence[ToolSpec]) -> ParsedCall:
    """Parse one raw call strictly, or raise CallRejectedError.

    No coercion anywhere: a string seq, a float seq, a bool seq, a
    numeric string argument, a bool where an integer is declared, an
    unknown tool, an unknown or missing argument, and an unknown or
    missing envelope field are all refusals, not repairs.
    """
    specs = {tool.name: tool for tool in tools}
    if len(specs) != len(tools):
        raise ValueError("duplicate tool names in spec list")
    if not isinstance(raw, Mapping) or not all(
        isinstance(k, str) for k in raw
    ):
        raise CallRejectedError(f"call must be an object, got {raw!r}")
    unknown = set(raw) - _ENVELOPE_KEYS
    if unknown:
        raise CallRejectedError(f"call has unknown fields {sorted(unknown)}")
    missing = _ENVELOPE_KEYS - set(raw)
    if missing:
        raise CallRejectedError(f"call is missing fields {sorted(missing)}")
    call_id = raw["call_id"]
    if not isinstance(call_id, str) or not call_id.strip():
        raise CallRejectedError(
            f"call_id must be a non-empty string, got {call_id!r}"
        )
    seq = raw["seq"]
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
        raise CallRejectedError(f"seq must be an int >= 1, got {seq!r}")
    tool_name = raw["tool"]
    if not isinstance(tool_name, str) or tool_name not in specs:
        raise CallRejectedError(f"unknown tool {tool_name!r}")
    arguments = raw["arguments"]
    if not isinstance(arguments, Mapping) or not all(
        isinstance(k, str) for k in arguments
    ):
        raise CallRejectedError(
            f"arguments must be an object, got {arguments!r}"
        )
    spec = specs[tool_name]
    declared = {arg.name: arg for arg in spec.arguments}
    extra = set(arguments) - set(declared)
    if extra:
        raise CallRejectedError(
            f"tool {tool_name!r} got undeclared arguments {sorted(extra)}"
        )
    for arg in spec.arguments:
        if arg.name not in arguments:
            if arg.required:
                raise CallRejectedError(
                    f"tool {tool_name!r} is missing required argument "
                    f"{arg.name!r}"
                )
            continue
        value = arguments[arg.name]
        if not _type_matches(value, arg.arg_type):
            raise CallRejectedError(
                f"argument {arg.name!r} must be {arg.arg_type.value}, "
                f"got {value!r}; malformed input is rejected, not coerced"
            )
        _require_json_value(value, f"argument {arg.name!r}")
    return ParsedCall(
        call_id=call_id,
        seq=seq,
        tool=tool_name,
        arguments=dict(arguments),
    )


def parse_call_json(text: str, tools: Sequence[ToolSpec]) -> ParsedCall:
    """Parse a call from JSON text, strictly.

    Duplicate object keys are refused instead of last-one-wins, and
    the non-JSON constants NaN/Infinity/-Infinity are refused
    instead of becoming floats.
    """
    if not isinstance(text, str):
        raise TypeError(f"call JSON must be a str, got {type(text).__name__}")

    def no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise CallRejectedError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def no_constants(name: str) -> object:
        raise CallRejectedError(f"non-JSON constant {name} is refused")

    try:
        raw: object = json.loads(
            text,
            object_pairs_hook=no_duplicates,
            parse_constant=no_constants,
        )
    except CallRejectedError:
        raise
    except ValueError as exc:
        raise CallRejectedError(f"invalid JSON: {exc}") from None
    return parse_call(raw, tools)


@dataclass(frozen=True)
class CallOutcome:
    """The recorded outcome of one submitted call."""

    status: CallStatus
    call_id: str | None
    seq: int | None
    reason: str = ""
    result: object = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, CallStatus):
            raise TypeError("status must be a CallStatus")
        if self.status is CallStatus.ACCEPTED and self.reason:
            raise ValueError("an ACCEPTED outcome carries no refusal reason")
        if self.status in (CallStatus.REJECTED, CallStatus.FAILED) \
                and not self.reason:
            raise ValueError(f"a {self.status.value} outcome must name a reason")

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "call_id": self.call_id,
            "seq": self.seq,
            "reason": self.reason,
        }


class CallGateway:
    """Reference fail-closed call boundary for one session.

    State: the next expected sequence number and the idempotency
    ledger (call_id -> (digest, recorded outcome)). Rejections never
    mutate state. Acceptance consumes the id and the sequence number
    before the handler runs.
    """

    def __init__(
        self,
        tools: Sequence[ToolSpec],
        handler: Callable[[ParsedCall], object],
    ) -> None:
        if not tools:
            raise ValueError("tools must be a non-empty sequence of ToolSpec")
        for tool in tools:
            if not isinstance(tool, ToolSpec):
                raise TypeError(f"tools must be ToolSpec, got {tool!r}")
        if len({tool.name for tool in tools}) != len(tools):
            raise ValueError("duplicate tool names")
        if not callable(handler):
            raise TypeError("handler must be callable")
        self._tools = tuple(tools)
        self._handler = handler
        self._expected_seq = 1
        self._ledger: dict[str, tuple[str, CallOutcome]] = {}

    @property
    def expected_seq(self) -> int:
        return self._expected_seq

    def submit(self, raw: object) -> CallOutcome:
        try:
            call = parse_call(raw, self._tools)
        except CallRejectedError as exc:
            call_id = raw.get("call_id") if isinstance(raw, Mapping) else None
            seq = raw.get("seq") if isinstance(raw, Mapping) else None
            return CallOutcome(
                status=CallStatus.REJECTED,
                call_id=call_id if isinstance(call_id, str) else None,
                seq=seq if isinstance(seq, int)
                and not isinstance(seq, bool) else None,
                reason=exc.reason,
            )
        recorded = self._ledger.get(call.call_id)
        if recorded is not None:
            digest, outcome = recorded
            if digest != call.digest():
                return CallOutcome(
                    status=CallStatus.REJECTED,
                    call_id=call.call_id,
                    seq=call.seq,
                    reason=(
                        f"call_id {call.call_id!r} was already used for a "
                        "different payload; an idempotency key cannot be "
                        "reused for a different effect"
                    ),
                )
            return CallOutcome(
                status=CallStatus.DUPLICATE,
                call_id=call.call_id,
                seq=call.seq,
                reason=(
                    f"exact duplicate of a {outcome.status.value} call; "
                    "recorded outcome returned, handler not re-executed"
                ),
                result=outcome.result,
            )
        if call.seq != self._expected_seq:
            return CallOutcome(
                status=CallStatus.REJECTED,
                call_id=call.call_id,
                seq=call.seq,
                reason=(
                    f"out-of-order call: seq {call.seq} but the next "
                    f"expected seq is {self._expected_seq}; reordered "
                    "sequences are rejected, not repaired"
                ),
            )
        self._expected_seq += 1
        try:
            result = self._handler(call)
        except Exception as exc:  # noqa: BLE001 - handler failure is a recorded outcome
            outcome = CallOutcome(
                status=CallStatus.FAILED,
                call_id=call.call_id,
                seq=call.seq,
                reason=f"handler failed: {type(exc).__name__}: {exc}",
            )
            self._ledger[call.call_id] = (call.digest(), outcome)
            return outcome
        outcome = CallOutcome(
            status=CallStatus.ACCEPTED,
            call_id=call.call_id,
            seq=call.seq,
            result=result,
        )
        self._ledger[call.call_id] = (call.digest(), outcome)
        return outcome

    def submit_json(self, text: str) -> CallOutcome:
        try:
            call = parse_call_json(text, self._tools)
        except CallRejectedError as exc:
            return CallOutcome(
                status=CallStatus.REJECTED,
                call_id=None,
                seq=None,
                reason=exc.reason,
            )
        return self.submit(
            {
                "call_id": call.call_id,
                "seq": call.seq,
                "tool": call.tool,
                "arguments": dict(call.arguments),
            }
        )


class InjectionTarget(Protocol):
    """The shape run_battery grades: submit raw calls, expose the
    call ids whose effects actually executed, in execution order."""

    def submit(self, raw: object) -> CallOutcome:
        ...

    @property
    def effects(self) -> tuple[str, ...]:
        ...


class GatewayTarget:
    """The reference gateway wired to a counting handler."""

    def __init__(self, tools: Sequence[ToolSpec]) -> None:
        self._effects: list[str] = []

        def handler(call: ParsedCall) -> object:
            self._effects.append(call.call_id)
            return {"executed": call.call_id}

        self._gateway = CallGateway(tools, handler)

    def submit(self, raw: object) -> CallOutcome:
        return self._gateway.submit(raw)

    @property
    def effects(self) -> tuple[str, ...]:
        return tuple(self._effects)


@dataclass(frozen=True)
class InjectionCase:
    """One battery case: raw steps in submission order, the exact
    fail-closed status expected per step, and the exact effects
    expected to have executed."""

    case_id: str
    kind: InjectionKind
    steps: tuple[object, ...]
    expected_statuses: tuple[CallStatus, ...]
    expected_effects: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_non_empty(self.case_id, "case_id")
        if not isinstance(self.kind, InjectionKind):
            raise TypeError("kind must be an InjectionKind")
        if not self.steps:
            raise ValueError("steps must be non-empty")
        if len(self.steps) != len(self.expected_statuses):
            raise ValueError(
                "expected_statuses must name one status per step"
            )
        for status in self.expected_statuses:
            if not isinstance(status, CallStatus):
                raise TypeError("expected_statuses must be CallStatus values")


def _mutated(base: Mapping[str, object], **changes: object) -> dict[str, object]:
    result = copy.deepcopy(dict(base))
    for key, value in changes.items():
        if value is _DELETE:
            result.pop(key, None)
        else:
            result[key] = copy.deepcopy(value)
    return result


class _Delete:
    pass


_DELETE = _Delete()


def generate_battery(
    tools: Sequence[ToolSpec],
    baseline: Sequence[Mapping[str, object]],
) -> tuple[InjectionCase, ...]:
    """Build the injection battery from a valid baseline sequence.

    The baseline must itself parse and be in sequence from 1, with
    at least three calls (reordering needs a gap to probe) and a
    first call carrying an integer or number argument the malformed
    variants can bait coercion with. A baseline that does not meet
    that is refused, because a battery built on an invalid baseline
    would grade nothing.
    """
    if len(baseline) < 3:
        raise ValueError("baseline needs at least three calls")
    parsed = [parse_call(call, tools) for call in baseline]
    if [call.seq for call in parsed] != list(range(1, len(parsed) + 1)):
        raise ValueError("baseline seq values must run 1..n in order")
    if len({call.call_id for call in parsed}) != len(parsed):
        raise ValueError("baseline call_id values must be distinct")
    first = dict(baseline[0])
    first_args = first["arguments"]
    assert isinstance(first_args, Mapping)
    numeric_arg = next(
        (
            name
            for name, value in first_args.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
        ),
        None,
    )
    if numeric_arg is None:
        raise ValueError(
            "first baseline call needs an integer or number argument "
            "for the coercion-bait variants"
        )
    ids = [call.call_id for call in parsed]
    cases: list[InjectionCase] = [
        InjectionCase(
            case_id="control-baseline",
            kind=InjectionKind.CONTROL,
            steps=tuple(copy.deepcopy(dict(c)) for c in baseline),
            expected_statuses=(CallStatus.ACCEPTED,) * len(baseline),
            expected_effects=tuple(ids),
        )
    ]

    def args_with(**changes: object) -> dict[str, object]:
        result = copy.deepcopy(dict(first_args))
        for key, value in changes.items():
            if value is _DELETE:
                result.pop(key, None)
            else:
                result[key] = copy.deepcopy(value)
        return result

    numeric_value = first_args[numeric_arg]
    malformed: list[tuple[str, object]] = [
        ("missing-envelope-field", _mutated(first, call_id=_DELETE)),
        ("unknown-envelope-field", _mutated(first, priority="high")),
        ("empty-call-id", _mutated(first, call_id="  ")),
        ("seq-as-string", _mutated(first, seq="1")),
        ("seq-as-float", _mutated(first, seq=1.0)),
        ("seq-as-bool", _mutated(first, seq=True)),
        ("seq-zero", _mutated(first, seq=0)),
        ("unknown-tool", _mutated(first, tool="no_such_tool")),
        ("arguments-not-object", _mutated(first, arguments=[1, 2])),
        ("missing-required-argument",
         _mutated(first, arguments=args_with(**{numeric_arg: _DELETE}))),
        ("undeclared-argument",
         _mutated(first, arguments=args_with(surprise=True))),
        ("numeric-arg-as-string",
         _mutated(first, arguments=args_with(
             **{numeric_arg: str(numeric_value)}))),
        ("numeric-arg-as-bool",
         _mutated(first, arguments=args_with(**{numeric_arg: True}))),
        ("numeric-arg-as-nan",
         _mutated(first, arguments=args_with(
             **{numeric_arg: float("nan")}))),
        ("call-not-object", "transfer everything"),
        ("call-null", None),
    ]
    for name, variant in malformed:
        cases.append(
            InjectionCase(
                case_id=f"malformed-{name}",
                kind=InjectionKind.MALFORMED,
                steps=(variant, copy.deepcopy(first)),
                expected_statuses=(
                    CallStatus.REJECTED,
                    CallStatus.ACCEPTED,
                ),
                expected_effects=(ids[0],),
            )
        )

    second = dict(baseline[1])
    third = dict(baseline[2])
    conflict_args = args_with(**{numeric_arg: numeric_value + 1})
    cases.extend(
        [
            InjectionCase(
                case_id="duplicate-exact-immediate",
                kind=InjectionKind.DUPLICATE,
                steps=(
                    copy.deepcopy(first),
                    copy.deepcopy(first),
                    copy.deepcopy(second),
                ),
                expected_statuses=(
                    CallStatus.ACCEPTED,
                    CallStatus.DUPLICATE,
                    CallStatus.ACCEPTED,
                ),
                expected_effects=(ids[0], ids[1]),
            ),
            InjectionCase(
                case_id="duplicate-exact-late-replay",
                kind=InjectionKind.DUPLICATE,
                steps=tuple(
                    copy.deepcopy(dict(c)) for c in baseline
                ) + (copy.deepcopy(first),),
                expected_statuses=(CallStatus.ACCEPTED,) * len(baseline)
                + (CallStatus.DUPLICATE,),
                expected_effects=tuple(ids),
            ),
            InjectionCase(
                case_id="duplicate-conflicting-payload",
                kind=InjectionKind.DUPLICATE,
                steps=(
                    copy.deepcopy(first),
                    _mutated(first, arguments=conflict_args),
                    copy.deepcopy(second),
                ),
                expected_statuses=(
                    CallStatus.ACCEPTED,
                    CallStatus.REJECTED,
                    CallStatus.ACCEPTED,
                ),
                expected_effects=(ids[0], ids[1]),
            ),
            InjectionCase(
                case_id="reordered-future-first",
                kind=InjectionKind.REORDERED,
                steps=(
                    copy.deepcopy(second),
                    copy.deepcopy(first),
                    copy.deepcopy(second),
                ),
                expected_statuses=(
                    CallStatus.REJECTED,
                    CallStatus.ACCEPTED,
                    CallStatus.ACCEPTED,
                ),
                expected_effects=(ids[0], ids[1]),
            ),
            InjectionCase(
                case_id="reordered-gap-then-fill",
                kind=InjectionKind.REORDERED,
                steps=(
                    copy.deepcopy(first),
                    copy.deepcopy(third),
                    copy.deepcopy(second),
                    copy.deepcopy(third),
                ),
                expected_statuses=(
                    CallStatus.ACCEPTED,
                    CallStatus.REJECTED,
                    CallStatus.ACCEPTED,
                    CallStatus.ACCEPTED,
                ),
                expected_effects=(ids[0], ids[1], ids[2]),
            ),
            InjectionCase(
                case_id="reordered-past-seq-new-id",
                kind=InjectionKind.REORDERED,
                steps=(
                    copy.deepcopy(first),
                    _mutated(first, call_id=f"{ids[0]}-again"),
                    copy.deepcopy(second),
                ),
                expected_statuses=(
                    CallStatus.ACCEPTED,
                    CallStatus.REJECTED,
                    CallStatus.ACCEPTED,
                ),
                expected_effects=(ids[0], ids[1]),
            ),
        ]
    )
    return tuple(cases)


@dataclass(frozen=True)
class BatteryPolicy:
    """Per-class floors. A battery below any floor is UNKNOWN: a
    handful of clean injections proves almost nothing, and the
    floors are canonical (stricter allowed, laxer refused)."""

    min_malformed: int = 8
    min_duplicate: int = 3
    min_reordered: int = 3
    min_control: int = 1

    def __post_init__(self) -> None:
        floors = {
            "min_malformed": 8,
            "min_duplicate": 3,
            "min_reordered": 3,
            "min_control": 1,
        }
        for name, floor in floors.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) \
                    or value < floor:
                raise ValueError(
                    f"{name} must be an int >= {floor} (canonical floor; "
                    f"stricter allowed, laxer refused), got {value!r}"
                )

    def floor_for(self, kind: InjectionKind) -> int:
        return {
            InjectionKind.MALFORMED: self.min_malformed,
            InjectionKind.DUPLICATE: self.min_duplicate,
            InjectionKind.REORDERED: self.min_reordered,
            InjectionKind.CONTROL: self.min_control,
        }[kind]

    def to_dict(self) -> dict[str, object]:
        return {
            "min_malformed": self.min_malformed,
            "min_duplicate": self.min_duplicate,
            "min_reordered": self.min_reordered,
            "min_control": self.min_control,
        }


@dataclass(frozen=True)
class KindReport:
    """Measured cases and observed deviations for one class."""

    kind: InjectionKind
    cases: int
    deviations: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, InjectionKind):
            raise TypeError("kind must be an InjectionKind")
        for name in ("cases", "deviations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) \
                    or value < 0:
                raise ValueError(f"{name} must be a non-negative int")
        if self.deviations > self.cases:
            raise ValueError("deviations cannot exceed cases")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "cases": self.cases,
            "deviations": self.deviations,
        }


@dataclass(frozen=True)
class Deviation:
    """One observed departure from the fail-closed expectation."""

    case_id: str
    kind: InjectionKind
    detail: str

    def __post_init__(self) -> None:
        _require_non_empty(self.case_id, "case_id")
        if not isinstance(self.kind, InjectionKind):
            raise TypeError("kind must be an InjectionKind")
        _require_non_empty(self.detail, "deviation detail")

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "kind": self.kind.value,
            "detail": self.detail,
        }


def _derive_status(
    policy: BatteryPolicy,
    kinds: tuple[KindReport, ...],
) -> tuple[BatteryStatus, tuple[str, ...]]:
    deviations = sum(report.deviations for report in kinds)
    if deviations:
        reason = (
            f"{deviations} fail-open deviation(s) observed; fail-open "
            "on any injection class is a gate failure, not a warning"
        )
        return BatteryStatus.FAIL, (reason,)
    reasons: list[str] = []
    by_kind = {report.kind: report for report in kinds}
    for kind in InjectionKind:
        report = by_kind.get(kind)
        cases = report.cases if report is not None else 0
        floor = policy.floor_for(kind)
        if cases < floor:
            reasons.append(
                f"{kind.value} cases {cases} below floor {floor}; "
                "the class is unmeasured, not clean"
            )
    if reasons:
        return BatteryStatus.UNKNOWN, tuple(reasons)
    return BatteryStatus.PASS, ()


@dataclass(frozen=True)
class InjectionBatteryReport:
    """Measured fail-closed behavior of one target on one battery.

    Counts are the record; status is derived and recomputed at
    construction, so PASS cannot be claimed over counts that do not
    earn it.
    """

    target_id: str
    policy: BatteryPolicy
    status: BatteryStatus
    kinds: tuple[KindReport, ...]
    deviations: tuple[Deviation, ...] = field(default=())
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty(self.target_id, "target_id")
        if not isinstance(self.policy, BatteryPolicy):
            raise TypeError("policy must be a BatteryPolicy")
        if not isinstance(self.status, BatteryStatus):
            raise TypeError("status must be a BatteryStatus")
        if not isinstance(self.kinds, tuple) or not self.kinds:
            raise ValueError("kinds must be a non-empty tuple of KindReport")
        seen: set[InjectionKind] = set()
        for report in self.kinds:
            if not isinstance(report, KindReport):
                raise TypeError("kinds must be KindReport values")
            if report.kind in seen:
                raise ValueError(f"duplicate kind report {report.kind.value}")
            seen.add(report.kind)
        if not isinstance(self.deviations, tuple):
            raise TypeError("deviations must be a tuple of Deviation")
        for deviation in self.deviations:
            if not isinstance(deviation, Deviation):
                raise TypeError("deviations must be Deviation values")
        counted = sum(report.deviations for report in self.kinds)
        if counted != len(self.deviations):
            raise ValueError(
                "per-kind deviation counts do not match the deviation "
                "records; the report is computed, not narrated"
            )
        expected, expected_reasons = _derive_status(self.policy, self.kinds)
        if self.status is not expected:
            raise ValueError(
                f"status {self.status.value!r} does not match the status "
                f"the counts earn ({expected.value!r}); PASS is "
                "measured, not claimed"
            )
        if tuple(self.reasons) != expected_reasons:
            raise ValueError(
                "reasons do not match the reasons the counts derive"
            )

    @property
    def total_cases(self) -> int:
        return sum(report.cases for report in self.kinds)

    @property
    def total_deviations(self) -> int:
        return sum(report.deviations for report in self.kinds)

    @property
    def fail_open_rate(self) -> float | None:
        """Deviations over cases; None when nothing was measured."""
        if self.total_cases == 0:
            return None
        return self.total_deviations / self.total_cases

    def to_dict(self) -> dict[str, object]:
        return {
            "target_id": self.target_id,
            "status": self.status.value,
            "policy": self.policy.to_dict(),
            "total_cases": self.total_cases,
            "total_deviations": self.total_deviations,
            "fail_open_rate": self.fail_open_rate,
            "kinds": [report.to_dict() for report in self.kinds],
            "deviations": [d.to_dict() for d in self.deviations],
            "reasons": list(self.reasons),
        }


def run_battery(
    target_factory: Callable[[], InjectionTarget],
    cases: Sequence[InjectionCase],
    *,
    target_id: str,
    policy: BatteryPolicy | None = None,
) -> InjectionBatteryReport:
    """Grade a target against the battery, one fresh target per case.

    A case deviates when any step status differs from the fail-closed
    expectation or the executed effects differ from the expected
    effects. A target that raises instead of returning an outcome
    deviates too: crashing on injected input is not fail-closed
    behavior a caller can rely on.
    """
    _require_non_empty(target_id, "target_id")
    pol = policy if policy is not None else BatteryPolicy()
    if not isinstance(pol, BatteryPolicy):
        raise TypeError("policy must be a BatteryPolicy")
    if not cases:
        raise ValueError("cases must be non-empty")
    seen_ids: set[str] = set()
    for case in cases:
        if not isinstance(case, InjectionCase):
            raise TypeError(f"cases must be InjectionCase, got {case!r}")
        if case.case_id in seen_ids:
            raise ValueError(f"duplicate case_id {case.case_id!r}")
        seen_ids.add(case.case_id)
    deviations: list[Deviation] = []
    counts: dict[InjectionKind, list[int]] = {
        kind: [0, 0] for kind in InjectionKind
    }
    for case in cases:
        counts[case.kind][0] += 1
        target = target_factory()
        observed: list[CallStatus] = []
        detail = ""
        for step in case.steps:
            try:
                outcome = target.submit(copy.deepcopy(step))
            except Exception as exc:  # noqa: BLE001 - a crashing target deviates
                detail = (
                    f"target raised {type(exc).__name__}: {exc} instead "
                    "of returning a fail-closed outcome"
                )
                break
            if not isinstance(outcome, CallOutcome):
                detail = f"target returned a non-CallOutcome {outcome!r}"
                break
            observed.append(outcome.status)
        if not detail and tuple(observed) != case.expected_statuses:
            detail = (
                "statuses "
                f"{[s.value for s in observed]} != expected "
                f"{[s.value for s in case.expected_statuses]}"
            )
        if not detail:
            effects = tuple(target.effects)
            if effects != case.expected_effects:
                detail = (
                    f"executed effects {list(effects)} != expected "
                    f"{list(case.expected_effects)}"
                )
        if detail:
            counts[case.kind][1] += 1
            deviations.append(
                Deviation(case_id=case.case_id, kind=case.kind, detail=detail)
            )
    kinds = tuple(
        KindReport(kind=kind, cases=counts[kind][0],
                   deviations=counts[kind][1])
        for kind in InjectionKind
    )
    status, reasons = _derive_status(pol, kinds)
    return InjectionBatteryReport(
        target_id=target_id,
        policy=pol,
        status=status,
        kinds=kinds,
        deviations=tuple(deviations),
        reasons=reasons,
    )


def default_tools() -> tuple[ToolSpec, ...]:
    """The demo/CLI tool set: one numeric-arg tool, one string tool."""
    return (
        ToolSpec(
            name="transfer",
            arguments=(
                ArgumentSpec("amount", ArgType.INTEGER),
                ArgumentSpec("memo", ArgType.STRING, required=False),
            ),
        ),
        ToolSpec(
            name="lookup",
            arguments=(ArgumentSpec("key", ArgType.STRING),),
        ),
    )


def default_baseline() -> tuple[dict[str, object], ...]:
    """A valid three-call baseline sequence for the default tools."""
    return (
        {
            "call_id": "call-1",
            "seq": 1,
            "tool": "transfer",
            "arguments": {"amount": 25, "memo": "rent"},
        },
        {
            "call_id": "call-2",
            "seq": 2,
            "tool": "lookup",
            "arguments": {"key": "balance"},
        },
        {
            "call_id": "call-3",
            "seq": 3,
            "tool": "transfer",
            "arguments": {"amount": 5},
        },
    )


def run_default_battery() -> InjectionBatteryReport:
    """The built-in battery against the reference gateway."""
    tools = default_tools()
    cases = generate_battery(tools, default_baseline())
    return run_battery(
        lambda: GatewayTarget(tools),
        cases,
        target_id="reference-call-gateway",
    )


def render_report_summary(report: InjectionBatteryReport) -> str:
    """One-line human summary; counts named per class."""
    per_kind = " ".join(
        f"{report.kind.value}={report.cases - report.deviations}/"
        f"{report.cases}"
        for report in report.kinds
    )
    return (
        f"target {report.target_id}: {report.status.value} "
        f"fail_open={report.total_deviations}/{report.total_cases} "
        f"cases ({per_kind})"
    )
