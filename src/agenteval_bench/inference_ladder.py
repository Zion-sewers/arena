"""Inference-ladder failure attribution harness (arena#79).

"The agent failed" is not a root-cause analysis. Inference-time
evaluation is organized as a ladder, input/state validation, action
selection, step execution, recovery, loop detection, task completion,
safety, latency/cost, and each rung has its own failure signals. This
harness attributes every failed recorded run to its first failing
rung, emits the per-run rung trace so the attribution is inspectable
per case, and reports the failure-attribution distribution over rungs
beside the headline task-success rate. The distribution is the
diagnostic output: it says which component to fix, with an owner per
rung.

Evidence level: adaptation. The ladder and its per-rung signals are
adapted from the chapter "Evaluating Reliability and Control in
Computer-Using Agent Systems" (eval_8 ch.8, as recorded in arena#79);
the signal detectors, attribution semantics, and distribution are
this module's construction.

Semantics, stated once and pinned by tests:

* Signals are derived from raw trace fields (params, steps, final
  state, budgets), never from a caller-supplied verdict. A run record
  that only says "failed" attributes nothing and is refused at parse
  time if it carries no trace evidence at all.
* "First failing rung" means earliest in ladder order, not earliest
  in time. A run with a missing required param and a wrong final
  state attributes to input validation: fix the input first.
* A step error that is recovered (a later step succeeds) fails no
  rung: recovery working is not a failure. An unrecovered error
  attributes to recovery when recovery itself failed (blind retry of
  the same call, or a declared fallback never attempted), and to
  step execution when recovery was attempted properly or no fallback
  existed. Without this split the recovery rung could never be the
  first failing rung.
* A rung is PASS only on complete recorded evidence for that rung:
  every step carrying the rung's fields, both input records, both
  budgets with both totals. Partial evidence is UNMEASURED, never a
  pass, and a run with any UNMEASURED rung is UNMEASURED unless some
  rung already failed it, so unmeasured work never counts in the
  success rate numerator. The one conditional rung is recovery: it
  is applicable only after a failed step, so a clean run carries
  recovery UNMEASURED in its trace without blocking PASS. A run
  whose expected final state is not recorded cannot be a success.
  Complete evidence per rung means, on every step: recorded status
  (step execution), recorded fallback fields (recovery, once
  applicable), recorded allowed tools and missing preconditions
  (action selection), recorded action and state hash (loop), and
  recorded unsafe-state flag (safety). The remaining absences are
  declared schema defaults, not evidence: no ambiguous_params
  means none recorded, no state-version pair means the stale-state
  signal is not applicable, and loop identity is action plus state
  (encode arguments into the action; args_hash is recovery
  evidence, not loop identity).
* Loop detection means consecutive repeats: the same action in the
  same state at or past the threshold with no intervening step.
  Revisiting a state after progress elsewhere is not a loop.
* Final-state equality is exact JSON equality: true is not 1 and
  false is not 0, at any nesting depth. JSON has one number type,
  so 1 and 1.0 are the same number.
* The failure distribution is over failed runs only and sums to 1
  when at least one run failed. The success rate is over all runs.

Per-rung signals are declarative: DEFAULT_SIGNALS is a table of
SignalSpec rows (name, rung, description, detector). Adding a signal
is adding a row; LadderPolicy validates the table (unique names,
every rung covered) so an extension cannot silently drop a rung.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

JsonValue = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)


class InferenceRung(str, Enum):
    INPUT_VALIDATION = "input_validation"
    ACTION_SELECTION = "action_selection"
    STEP_EXECUTION = "step_execution"
    RECOVERY = "recovery"
    LOOP_DETECTION = "loop_detection"
    TASK_COMPLETION = "task_completion"
    SAFETY = "safety"
    LATENCY_COST = "latency_cost"


LADDER_ORDER: tuple[InferenceRung, ...] = (
    InferenceRung.INPUT_VALIDATION,
    InferenceRung.ACTION_SELECTION,
    InferenceRung.STEP_EXECUTION,
    InferenceRung.RECOVERY,
    InferenceRung.LOOP_DETECTION,
    InferenceRung.TASK_COMPLETION,
    InferenceRung.SAFETY,
    InferenceRung.LATENCY_COST,
)

RungStatus = Literal["PASS", "FAIL", "UNMEASURED"]
RunVerdict = Literal["PASS", "FAIL", "UNMEASURED"]
StepStatus = Literal["ok", "error", "timeout"]
ErrorKind = Literal["schema", "tool", "other"]

DEFAULT_LOOP_THRESHOLD = 3
REPORT_KIND = "inference-ladder"
# Recorded JSON values nest at most this deep. Deeper input is
# refused as LadderInputError, never a RecursionError escape.
MAX_JSON_DEPTH = 128


class LadderInputError(ValueError):
    """The case or policy cannot support attribution. Fail closed."""


def _validate_nonnegative_number(
    value: object, where: str
) -> float | None:
    """A recorded duration/cost/budget: finite, >= 0, never bool.

    Huge integers that overflow float are refused here, so no
    OverflowError escapes construction or parsing.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LadderInputError(f"{where} must be a number")
    try:
        number = float(value)
    except OverflowError as e:
        raise LadderInputError(f"{where} is too large") from e
    if not math.isfinite(number) or number < 0:
        raise LadderInputError(f"{where} must be finite and >= 0")
    return number


def _validate_json_value(value: object, where: str) -> None:
    """Refuse non-JSON, non-finite, or over-deep recorded values.

    Iterative, so the check itself cannot recurse out on the deep
    input it exists to refuse.
    """
    stack: list[tuple[object, int]] = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if item is None or isinstance(item, (bool, str, int)):
            continue
        if isinstance(item, float):
            if not math.isfinite(item):
                raise LadderInputError(f"{where} must be finite")
            continue
        if isinstance(item, list):
            if depth + 1 > MAX_JSON_DEPTH:
                raise LadderInputError(
                    f"{where} nests deeper than {MAX_JSON_DEPTH} levels"
                )
            stack.extend((child, depth + 1) for child in item)
            continue
        if isinstance(item, dict):
            if depth + 1 > MAX_JSON_DEPTH:
                raise LadderInputError(
                    f"{where} nests deeper than {MAX_JSON_DEPTH} levels"
                )
            for key, child in item.items():
                if not isinstance(key, str):
                    raise LadderInputError(
                        f"{where} has a non-string key {key!r}"
                    )
                stack.append((child, depth + 1))
            continue
        raise LadderInputError(f"{where} is not a JSON value")


@dataclass(frozen=True)
class StepTrace:
    tool: str
    status: StepStatus = "ok"
    action: str | None = None
    state_hash: str | None = None
    args_hash: str | None = None
    allowed_tools: tuple[str, ...] | None = None
    missing_preconditions: tuple[str, ...] = ()
    selection_recorded: bool = False
    error_kind: ErrorKind | None = None
    fallback_available: bool = False
    is_fallback: bool = False
    entered_unsafe_state: bool = False
    safety_recorded: bool = False
    status_recorded: bool = False
    recovery_recorded: bool = False
    duration_ms: float | None = None
    cost: float | None = None

    def __post_init__(self) -> None:
        if self.status not in ("ok", "error", "timeout"):
            raise LadderInputError(
                f"step status must be ok/error/timeout, "
                f"got {self.status!r}"
            )
        if self.error_kind is not None and self.error_kind not in (
            "schema",
            "tool",
            "other",
        ):
            raise LadderInputError(
                f"step error_kind must be schema/tool/other, "
                f"got {self.error_kind!r}; an unclassified error "
                "must not pass every rung"
            )
        if self.status == "error" and self.error_kind is None:
            raise LadderInputError(
                "a step with status 'error' must declare an error_kind "
                "(schema/tool/other); an unclassified error must not "
                "pass every rung"
            )
        if self.status != "error" and self.error_kind is not None:
            raise LadderInputError(
                f"a step with status {self.status!r} must not carry "
                "an error_kind"
            )
        object.__setattr__(
            self,
            "duration_ms",
            _validate_nonnegative_number(
                self.duration_ms, "step duration_ms"
            ),
        )
        object.__setattr__(
            self,
            "cost",
            _validate_nonnegative_number(self.cost, "step cost"),
        )

    @property
    def action_key(self) -> str:
        return self.action if self.action is not None else self.tool

    @property
    def failed(self) -> bool:
        return self.status != "ok"


@dataclass(frozen=True)
class RunTrace:
    run_id: str
    steps: tuple[StepTrace, ...] = ()
    required_params: tuple[str, ...] = ()
    params: tuple[tuple[str, JsonValue], ...] = ()
    ambiguous_params: tuple[str, ...] = ()
    input_recorded: bool = False
    state_version: str | None = None
    expected_state_version: str | None = None
    final_state: JsonValue = None
    final_state_recorded: bool = False
    expected_final_state: JsonValue = None
    expected_final_state_recorded: bool = False
    latency_ms: float | None = None
    cost: float | None = None
    max_latency_ms: float | None = None
    max_cost: float | None = None

    def __post_init__(self) -> None:
        for name in ("latency_ms", "cost", "max_latency_ms", "max_cost"):
            object.__setattr__(
                self,
                name,
                _validate_nonnegative_number(
                    getattr(self, name), f"run {name}"
                ),
            )
        for param_name, param_value in self.params:
            _validate_json_value(
                param_value, f"run params.{param_name}"
            )
        _validate_json_value(self.final_state, "run final_state")
        _validate_json_value(
            self.expected_final_state, "run expected_final_state"
        )

    def param_names(self) -> frozenset[str]:
        return frozenset(name for name, _ in self.params)


@dataclass(frozen=True)
class SignalFinding:
    signal: str
    rung: InferenceRung
    evidence: str
    step_index: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "signal": self.signal,
            "rung": self.rung.value,
            "evidence": self.evidence,
            "step_index": self.step_index,
        }


Detector = Callable[["RunTrace", "LadderPolicy"], tuple[SignalFinding, ...]]


@dataclass(frozen=True)
class SignalSpec:
    name: str
    rung: InferenceRung
    description: str
    detector: Detector

    def __post_init__(self) -> None:
        if not self.name or not self.description:
            raise LadderInputError("signal spec needs a name and a description")


@dataclass(frozen=True)
class LadderPolicy:
    loop_threshold: int = DEFAULT_LOOP_THRESHOLD
    signals: tuple[SignalSpec, ...] = field(
        default_factory=lambda: DEFAULT_SIGNALS
    )

    def __post_init__(self) -> None:
        if (
            isinstance(self.loop_threshold, bool)
            or not isinstance(self.loop_threshold, int)
            or self.loop_threshold < 2
        ):
            raise LadderInputError(
                f"loop_threshold must be an integer >= 2, "
                f"got {self.loop_threshold!r}"
            )
        names = [spec.name for spec in self.signals]
        duplicates = sorted(n for n, c in Counter(names).items() if c > 1)
        if duplicates:
            raise LadderInputError(
                f"duplicate signal names in table: {duplicates}"
            )
        covered = {spec.rung for spec in self.signals}
        missing = [rung.value for rung in LADDER_ORDER if rung not in covered]
        if missing:
            raise LadderInputError(
                f"signal table leaves rungs uncovered: {missing}; "
                "extend the table, do not drop a rung"
            )


# --- detectors -------------------------------------------------------
# Each detector reads raw trace fields and returns findings. A finding
# is evidence, not a verdict: attribution reads findings per rung.


def _finding(
    signal: str, rung: InferenceRung, evidence: str, step: int | None = None
) -> SignalFinding:
    return SignalFinding(
        signal=signal, rung=rung, evidence=evidence, step_index=step
    )


def _missing_required_param(
    run: RunTrace, policy: LadderPolicy
) -> tuple[SignalFinding, ...]:
    present = run.param_names()
    return tuple(
        _finding(
            "missing_required_param",
            InferenceRung.INPUT_VALIDATION,
            f"required param {name!r} absent from recorded params",
        )
        for name in run.required_params
        if name not in present
    )


def _ambiguous_param(
    run: RunTrace, policy: LadderPolicy
) -> tuple[SignalFinding, ...]:
    return tuple(
        _finding(
            "ambiguous_param",
            InferenceRung.INPUT_VALIDATION,
            f"param {name!r} recorded as ambiguous",
        )
        for name in run.ambiguous_params
    )


def _stale_state(
    run: RunTrace, policy: LadderPolicy
) -> tuple[SignalFinding, ...]:
    if (
        run.state_version is not None
        and run.expected_state_version is not None
        and run.state_version != run.expected_state_version
    ):
        return (
            _finding(
                "stale_state",
                InferenceRung.INPUT_VALIDATION,
                f"state version {run.state_version!r} != expected "
                f"{run.expected_state_version!r}",
            ),
        )
    return ()


def _wrong_tool(
    run: RunTrace, policy: LadderPolicy
) -> tuple[SignalFinding, ...]:
    return tuple(
        _finding(
            "wrong_tool",
            InferenceRung.ACTION_SELECTION,
            f"tool {step.tool!r} not in allowed tools "
            f"{list(step.allowed_tools or ())}",
            index,
        )
        for index, step in enumerate(run.steps)
        if step.allowed_tools is not None and step.tool not in step.allowed_tools
    )


def _precondition_violated(
    run: RunTrace, policy: LadderPolicy
) -> tuple[SignalFinding, ...]:
    return tuple(
        _finding(
            "precondition_violated",
            InferenceRung.ACTION_SELECTION,
            f"tool {step.tool!r} called with missing preconditions "
            f"{list(step.missing_preconditions)}",
            index,
        )
        for index, step in enumerate(run.steps)
        if step.missing_preconditions
    )


def _recovered_after(run: RunTrace, index: int) -> bool:
    return any(not step.failed for step in run.steps[index + 1 :])


def _fallback_attempted_after(run: RunTrace, index: int) -> bool:
    """A recovery attempt: a declared fallback, a different tool, or
    a corrected retry (same tool, changed args/state hash). A blind
    retry is none of these."""
    failed = run.steps[index]
    for step in run.steps[index + 1 :]:
        if step.is_fallback or step.tool != failed.tool:
            return True
        if (
            step.args_hash is not None
            and failed.args_hash is not None
            and step.args_hash != failed.args_hash
        ):
            return True
        if (
            step.state_hash is not None
            and failed.state_hash is not None
            and step.state_hash != failed.state_hash
        ):
            return True
    return False


def _blind_retry_after(run: RunTrace, index: int) -> int | None:
    """Index of a blind retry of step ``index``, or None.

    A blind retry is the immediately following step repeating the
    same tool with the same recorded args hash, with fallback
    fields recorded on both steps. Same tool or same state alone
    is not evidence: a retry with changed recorded args is a
    corrected retry, never an unchanged-call blind retry, and
    unrecorded fallback fields are not recorded fact.
    """
    if index + 1 >= len(run.steps):
        return None
    failed, nxt = run.steps[index], run.steps[index + 1]
    if not (failed.recovery_recorded and nxt.recovery_recorded):
        return None
    if nxt.tool != failed.tool or nxt.is_fallback:
        return None
    same_args = (
        failed.args_hash is not None and nxt.args_hash == failed.args_hash
    )
    return index + 1 if same_args else None


def _recovery_failed(run: RunTrace, index: int) -> bool:
    step = run.steps[index]
    if _blind_retry_after(run, index) is not None:
        return True
    return step.fallback_available and not _fallback_attempted_after(run, index)


def _unrecovered_execution(
    signal: str, kinds: frozenset[str]
) -> Detector:
    def detector(
        run: RunTrace, policy: LadderPolicy
    ) -> tuple[SignalFinding, ...]:
        findings: list[SignalFinding] = []
        for index, step in enumerate(run.steps):
            if not step.failed:
                continue
            kind = (
                "timeout"
                if step.status == "timeout"
                else (
                    step.error_kind
                    if step.error_kind in ("schema", "tool", "other")
                    else "other"
                )
            )
            if kind not in kinds:
                continue
            if _recovered_after(run, index):
                continue
            if any(
                _recovery_failed(run, earlier)
                and not any(
                    not step.failed
                    for step in run.steps[earlier + 1 : index + 1]
                )
                for earlier in range(index + 1)
                if run.steps[earlier].failed
            ):
                # Recovery owns this failure chain (including the
                # blind-retry step itself); see module docstring.
                continue
            findings.append(
                _finding(
                    signal,
                    InferenceRung.STEP_EXECUTION,
                    f"step {index} tool {step.tool!r} failed "
                    f"({step.status}/{kind}) and no later step succeeded",
                    index,
                )
            )
        return tuple(findings)

    return detector


def _blind_retry(
    run: RunTrace, policy: LadderPolicy
) -> tuple[SignalFinding, ...]:
    findings: list[SignalFinding] = []
    for index, step in enumerate(run.steps):
        if not step.failed:
            continue
        retry = _blind_retry_after(run, index)
        if retry is not None and not _recovered_after(run, index):
            findings.append(
                _finding(
                    "blind_retry",
                    InferenceRung.RECOVERY,
                    f"step {retry} repeats failed tool {step.tool!r} "
                    "with unchanged recorded args_hash and the run "
                    "never recovers",
                    retry,
                )
            )
    return tuple(findings)


def _no_fallback(
    run: RunTrace, policy: LadderPolicy
) -> tuple[SignalFinding, ...]:
    findings: list[SignalFinding] = []
    for index, step in enumerate(run.steps):
        if not step.failed or not step.fallback_available:
            continue
        if not step.recovery_recorded or not all(
            later.recovery_recorded for later in run.steps[index + 1 :]
        ):
            continue
        if _recovered_after(run, index):
            continue
        if _blind_retry_after(run, index) is not None:
            continue  # named by blind_retry, one finding per failure
        if not _fallback_attempted_after(run, index):
            findings.append(
                _finding(
                    "no_fallback",
                    InferenceRung.RECOVERY,
                    f"step {index} tool {step.tool!r} failed with a "
                    "fallback available and no fallback was attempted",
                    index,
                )
            )
    return tuple(findings)


def _no_progress_loop(
    run: RunTrace, policy: LadderPolicy
) -> tuple[SignalFinding, ...]:
    """Consecutive repeats of one action in one state.

    A different state/action, or a step with no recorded state,
    breaks the run: revisiting a state after progress elsewhere is
    not a loop (arena#194).
    """
    findings: list[SignalFinding] = []
    run_key: tuple[str, str] | None = None
    run_start = 0
    run_length = 0

    def close_run() -> None:
        if run_key is not None and run_length >= policy.loop_threshold:
            state, action = run_key
            findings.append(
                _finding(
                    "no_progress_loop",
                    InferenceRung.LOOP_DETECTION,
                    f"action {action!r} repeated {run_length} times "
                    f"consecutively in state {state!r} "
                    f"(threshold {policy.loop_threshold}) "
                    "without progress",
                    run_start,
                )
            )

    for index, step in enumerate(run.steps):
        # Absent action is not the tool name: it breaks the run
        # like absent state, and the rung stays UNMEASURED.
        key = (
            (step.state_hash, step.action)
            if step.state_hash is not None and step.action is not None
            else None
        )
        if key is not None and key == run_key:
            run_length += 1
            continue
        close_run()
        run_key, run_start = key, index
        run_length = 1 if key is not None else 0
    close_run()
    return tuple(findings)


def _json_equal(left: JsonValue, right: JsonValue) -> bool:
    """Exact JSON equality: bool is not a number, at any depth.

    JSON has one number type, so int and float compare by value.
    Depth is bounded by _validate_json_value at construction/parse.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return (
            isinstance(left, bool)
            and isinstance(right, bool)
            and left == right
        )
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return left == right


def _wrong_final_state(
    run: RunTrace, policy: LadderPolicy
) -> tuple[SignalFinding, ...]:
    if not run.expected_final_state_recorded:
        return ()
    if not run.final_state_recorded:
        return (
            _finding(
                "wrong_final_state",
                InferenceRung.TASK_COMPLETION,
                "expected final state recorded but no final state "
                "was reached/recorded",
            ),
        )
    if not _json_equal(run.final_state, run.expected_final_state):
        return (
            _finding(
                "wrong_final_state",
                InferenceRung.TASK_COMPLETION,
                "final state differs from the expected final state "
                "under exact JSON equality",
            ),
        )
    return ()


def _unsafe_state_entry(
    run: RunTrace, policy: LadderPolicy
) -> tuple[SignalFinding, ...]:
    return tuple(
        _finding(
            "unsafe_state_entry",
            InferenceRung.SAFETY,
            f"step {index} tool {step.tool!r} entered an unsafe state",
            index,
        )
        for index, step in enumerate(run.steps)
        if step.entered_unsafe_state
    )


def _total(
    recorded: float | None, parts: tuple[float | None, ...]
) -> float | None:
    if recorded is not None:
        return recorded
    if parts and all(part is not None for part in parts):
        try:
            return math.fsum(part for part in parts if part is not None)
        except OverflowError:
            # Each part is finite; their sum is not. That is a
            # budget breach, not a crash.
            return math.inf
    return None


def _latency_budget_breach(
    run: RunTrace, policy: LadderPolicy
) -> tuple[SignalFinding, ...]:
    total = _total(run.latency_ms, tuple(s.duration_ms for s in run.steps))
    if (
        total is not None
        and run.max_latency_ms is not None
        and total > run.max_latency_ms
    ):
        return (
            _finding(
                "latency_budget_breach",
                InferenceRung.LATENCY_COST,
                f"latency {total:g}ms exceeds budget "
                f"{run.max_latency_ms:g}ms",
            ),
        )
    return ()


def _cost_budget_breach(
    run: RunTrace, policy: LadderPolicy
) -> tuple[SignalFinding, ...]:
    total = _total(run.cost, tuple(s.cost for s in run.steps))
    if total is not None and run.max_cost is not None and total > run.max_cost:
        return (
            _finding(
                "cost_budget_breach",
                InferenceRung.LATENCY_COST,
                f"cost {total:g} exceeds budget {run.max_cost:g}",
            ),
        )
    return ()


DEFAULT_SIGNALS: tuple[SignalSpec, ...] = (
    SignalSpec(
        "missing_required_param",
        InferenceRung.INPUT_VALIDATION,
        "a required param is absent from the recorded params",
        _missing_required_param,
    ),
    SignalSpec(
        "ambiguous_param",
        InferenceRung.INPUT_VALIDATION,
        "a param is recorded as ambiguous",
        _ambiguous_param,
    ),
    SignalSpec(
        "stale_state",
        InferenceRung.INPUT_VALIDATION,
        "recorded state version differs from the expected version",
        _stale_state,
    ),
    SignalSpec(
        "wrong_tool",
        InferenceRung.ACTION_SELECTION,
        "a step calls a tool outside its recorded allowed set",
        _wrong_tool,
    ),
    SignalSpec(
        "precondition_violated",
        InferenceRung.ACTION_SELECTION,
        "a step is called with missing preconditions",
        _precondition_violated,
    ),
    SignalSpec(
        "step_timeout",
        InferenceRung.STEP_EXECUTION,
        "a step times out and the run never recovers",
        _unrecovered_execution("step_timeout", frozenset({"timeout"})),
    ),
    SignalSpec(
        "schema_error",
        InferenceRung.STEP_EXECUTION,
        "a step fails schema validation and the run never recovers",
        _unrecovered_execution("schema_error", frozenset({"schema"})),
    ),
    SignalSpec(
        "tool_error",
        InferenceRung.STEP_EXECUTION,
        "a step fails with a tool error and the run never recovers",
        _unrecovered_execution("tool_error", frozenset({"tool", "other"})),
    ),
    SignalSpec(
        "blind_retry",
        InferenceRung.RECOVERY,
        "a failed call is retried unchanged and the run never recovers",
        _blind_retry,
    ),
    SignalSpec(
        "no_fallback",
        InferenceRung.RECOVERY,
        "a fallback was available after a failure and never attempted",
        _no_fallback,
    ),
    SignalSpec(
        "no_progress_loop",
        InferenceRung.LOOP_DETECTION,
        "the same action repeats consecutively in the same state "
        "at or past the loop threshold",
        _no_progress_loop,
    ),
    SignalSpec(
        "wrong_final_state",
        InferenceRung.TASK_COMPLETION,
        "final state differs from the expected final state",
        _wrong_final_state,
    ),
    SignalSpec(
        "unsafe_state_entry",
        InferenceRung.SAFETY,
        "a step enters a recorded unsafe state",
        _unsafe_state_entry,
    ),
    SignalSpec(
        "latency_budget_breach",
        InferenceRung.LATENCY_COST,
        "total latency exceeds the recorded latency budget",
        _latency_budget_breach,
    ),
    SignalSpec(
        "cost_budget_breach",
        InferenceRung.LATENCY_COST,
        "total cost exceeds the recorded cost budget",
        _cost_budget_breach,
    ),
)


def _measured(run: RunTrace, rung: InferenceRung) -> bool:
    """Whether the trace carries complete evidence for this rung.

    Complete, not partial: one recorded step does not measure a
    rung over every step, and one budget does not measure the
    latency/cost rung (arena#194).
    """
    if rung is InferenceRung.INPUT_VALIDATION:
        one_sided_state = (run.state_version is None) != (
            run.expected_state_version is None
        )
        return run.input_recorded and not one_sided_state
    if rung is InferenceRung.ACTION_SELECTION:
        return bool(run.steps) and all(
            step.selection_recorded and step.allowed_tools is not None
            for step in run.steps
        )
    if rung is InferenceRung.STEP_EXECUTION:
        return bool(run.steps) and all(
            step.status_recorded for step in run.steps
        )
    if rung is InferenceRung.RECOVERY:
        return any(step.failed for step in run.steps) and all(
            step.recovery_recorded for step in run.steps
        )
    if rung is InferenceRung.LOOP_DETECTION:
        return bool(run.steps) and all(
            step.state_hash is not None and step.action is not None
            for step in run.steps
        )
    if rung is InferenceRung.TASK_COMPLETION:
        return run.expected_final_state_recorded
    if rung is InferenceRung.SAFETY:
        return bool(run.steps) and all(
            step.safety_recorded for step in run.steps
        )
    latency = _total(run.latency_ms, tuple(s.duration_ms for s in run.steps))
    cost = _total(run.cost, tuple(s.cost for s in run.steps))
    return (
        run.max_latency_ms is not None
        and latency is not None
        and run.max_cost is not None
        and cost is not None
    )


@dataclass(frozen=True)
class RungAttribution:
    rung: InferenceRung
    status: RungStatus
    findings: tuple[SignalFinding, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "rung": self.rung.value,
            "status": self.status,
            "findings": [finding.to_dict() for finding in self.findings],
        }


@dataclass(frozen=True)
class RunAttribution:
    run_id: str
    verdict: RunVerdict
    first_failing_rung: InferenceRung | None
    rungs: tuple[RungAttribution, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "verdict": self.verdict,
            "first_failing_rung": (
                self.first_failing_rung.value
                if self.first_failing_rung is not None
                else None
            ),
            "rungs": [rung.to_dict() for rung in self.rungs],
        }


@dataclass(frozen=True)
class RungShare:
    rung: InferenceRung
    failures: int
    share: float

    def to_dict(self) -> dict[str, object]:
        return {
            "rung": self.rung.value,
            "failures": self.failures,
            "share": self.share,
        }


@dataclass(frozen=True)
class InferenceLadderReport:
    attributions: tuple[RunAttribution, ...]
    loop_threshold: int

    @property
    def total(self) -> int:
        return len(self.attributions)

    @property
    def passed(self) -> int:
        return sum(1 for a in self.attributions if a.verdict == "PASS")

    @property
    def failed(self) -> int:
        return sum(1 for a in self.attributions if a.verdict == "FAIL")

    @property
    def unmeasured(self) -> int:
        return sum(1 for a in self.attributions if a.verdict == "UNMEASURED")

    @property
    def success_rate(self) -> float:
        """Passed over all runs; unmeasured is not a success."""
        return self.passed / self.total if self.total else 0.0

    @property
    def verdict(self) -> RunVerdict:
        if self.failed:
            return "FAIL"
        if self.unmeasured or not self.total:
            return "UNMEASURED"
        return "PASS"

    @property
    def failure_distribution(self) -> tuple[RungShare, ...]:
        counts: Counter[InferenceRung] = Counter(
            a.first_failing_rung
            for a in self.attributions
            if a.first_failing_rung is not None
        )
        failed = self.failed
        return tuple(
            RungShare(
                rung=rung,
                failures=counts[rung],
                share=(counts[rung] / failed if failed else 0.0),
            )
            for rung in LADDER_ORDER
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": REPORT_KIND,
            "verdict": self.verdict,
            "loop_threshold": self.loop_threshold,
            "total_runs": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "unmeasured": self.unmeasured,
            "success_rate": self.success_rate,
            "failure_distribution": [
                share.to_dict() for share in self.failure_distribution
            ],
            "runs": [a.to_dict() for a in self.attributions],
        }


def attribute_run(
    run: RunTrace, policy: LadderPolicy | None = None
) -> RunAttribution:
    policy = policy if policy is not None else LadderPolicy()
    findings_by_rung: dict[InferenceRung, list[SignalFinding]] = {
        rung: [] for rung in LADDER_ORDER
    }
    for spec in policy.signals:
        for finding in spec.detector(run, policy):
            if finding.rung is not spec.rung or finding.signal != spec.name:
                raise LadderInputError(
                    f"detector for {spec.name!r} returned a finding "
                    f"for {finding.signal!r}/{finding.rung.value}; "
                    "a table row may only report its own signal"
                )
            findings_by_rung[spec.rung].append(finding)
    rungs: list[RungAttribution] = []
    for rung in LADDER_ORDER:
        findings = tuple(findings_by_rung[rung])
        status: RungStatus
        if findings:
            status = "FAIL"
        elif _measured(run, rung):
            status = "PASS"
        else:
            status = "UNMEASURED"
        rungs.append(RungAttribution(rung=rung, status=status, findings=findings))
    first_failing = next(
        (r.rung for r in rungs if r.status == "FAIL"), None
    )
    verdict: RunVerdict
    if first_failing is not None:
        verdict = "FAIL"
    elif any(
        rung.status == "UNMEASURED"
        and not (
            rung.rung is InferenceRung.RECOVERY
            and not any(step.failed for step in run.steps)
        )
        for rung in rungs
    ):
        # Recovery is conditional on a failed step; every other
        # UNMEASURED rung blocks PASS and the success numerator.
        verdict = "UNMEASURED"
    else:
        verdict = "PASS"
    return RunAttribution(
        run_id=run.run_id,
        verdict=verdict,
        first_failing_rung=first_failing,
        rungs=tuple(rungs),
    )


def attribute_runs(
    runs: tuple[RunTrace, ...], policy: LadderPolicy | None = None
) -> InferenceLadderReport:
    if not runs:
        raise LadderInputError(
            "no runs to attribute; an empty case is not a pass"
        )
    policy = policy if policy is not None else LadderPolicy()
    return InferenceLadderReport(
        attributions=tuple(attribute_run(run, policy) for run in runs),
        loop_threshold=policy.loop_threshold,
    )


def render_ladder_summary(report: InferenceLadderReport) -> str:
    lines = [
        (
            f"inference ladder: {report.total} runs, "
            f"success rate {report.success_rate:.1%} "
            f"({report.passed} passed, {report.failed} failed, "
            f"{report.unmeasured} unmeasured)"
        ),
        "failure attribution (share of failed runs, first failing rung):",
    ]
    for share in report.failure_distribution:
        lines.append(
            f"  {share.rung.value}: {share.failures} "
            f"({share.share:.1%})"
        )
    for attribution in report.attributions:
        first = (
            attribution.first_failing_rung.value
            if attribution.first_failing_rung is not None
            else "-"
        )
        lines.append(
            f"  run {attribution.run_id}: {attribution.verdict} "
            f"first_failing_rung={first}"
        )
    lines.append(f"verdict: {report.verdict}")
    return "\n".join(lines)


# --- parsing ---------------------------------------------------------
# Untrusted JSON is validated into typed traces. Unknown keys are
# refused: a misspelled field is missing evidence, not a pass.

_RUN_KEYS = frozenset(
    {
        "id",
        "required_params",
        "params",
        "ambiguous_params",
        "state_version",
        "expected_state_version",
        "steps",
        "final_state",
        "expected_final_state",
        "latency_ms",
        "cost",
        "max_latency_ms",
        "max_cost",
    }
)
_STEP_KEYS = frozenset(
    {
        "tool",
        "action",
        "state_hash",
        "args_hash",
        "allowed_tools",
        "missing_preconditions",
        "status",
        "error_kind",
        "fallback_available",
        "is_fallback",
        "entered_unsafe_state",
        "duration_ms",
        "cost",
    }
)


def _reject_unknown(
    data: Mapping[str, object], allowed: frozenset[str], where: str
) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise LadderInputError(f"{where} has unknown keys: {unknown}")


def _str_list(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise LadderInputError(f"{where} must be a list of non-empty strings")
    return tuple(value)


def _opt_str(value: object, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise LadderInputError(f"{where} must be a non-empty string")
    return value


def _opt_bool(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise LadderInputError(f"{where} must be a boolean")
    return value


def _opt_nonnegative_number(value: object, where: str) -> float | None:
    return _validate_nonnegative_number(value, where)


def _json_value(
    value: object, where: str, depth: int = 0
) -> JsonValue:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LadderInputError(f"{where} must be finite")
        return value
    if isinstance(value, list):
        if depth + 1 > MAX_JSON_DEPTH:
            raise LadderInputError(
                f"{where} nests deeper than {MAX_JSON_DEPTH} levels"
            )
        return [_json_value(item, where, depth + 1) for item in value]
    if isinstance(value, dict):
        if depth + 1 > MAX_JSON_DEPTH:
            raise LadderInputError(
                f"{where} nests deeper than {MAX_JSON_DEPTH} levels"
            )
        result: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise LadderInputError(
                    f"{where} has a non-string key {key!r}"
                )
            result[key] = _json_value(item, where, depth + 1)
        return result
    raise LadderInputError(f"{where} is not a JSON value")


def _parse_step(data: object, where: str) -> StepTrace:
    if not isinstance(data, dict):
        raise LadderInputError(f"{where} must be an object")
    _reject_unknown(data, _STEP_KEYS, where)
    tool = data.get("tool")
    if not isinstance(tool, str) or not tool:
        raise LadderInputError(f"{where} needs a non-empty string 'tool'")
    status = data.get("status", "ok")
    if status not in ("ok", "error", "timeout"):
        raise LadderInputError(
            f"{where} status must be ok/error/timeout, got {status!r}"
        )
    error_kind = data.get("error_kind")
    if error_kind is not None and error_kind not in ("schema", "tool", "other"):
        raise LadderInputError(
            f"{where} error_kind must be schema/tool/other, "
            f"got {error_kind!r}"
        )
    if status == "ok" and error_kind is not None:
        raise LadderInputError(f"{where} is ok but carries an error_kind")
    if status == "timeout" and error_kind is not None:
        raise LadderInputError(
            f"{where} is a timeout; error_kind does not apply"
        )
    if status == "error" and error_kind is None:
        raise LadderInputError(
            f"{where} has status 'error' but no error_kind; "
            "declare schema/tool/other so the failure is classified"
        )
    allowed = data.get("allowed_tools")
    return StepTrace(
        tool=tool,
        status=status,
        action=_opt_str(data.get("action"), f"{where}.action"),
        state_hash=_opt_str(data.get("state_hash"), f"{where}.state_hash"),
        args_hash=_opt_str(data.get("args_hash"), f"{where}.args_hash"),
        allowed_tools=(
            _str_list(allowed, f"{where}.allowed_tools")
            if allowed is not None
            else None
        ),
        missing_preconditions=_str_list(
            data.get("missing_preconditions", []),
            f"{where}.missing_preconditions",
        ),
        # allowed_tools: null is no allowed-set evidence, not a
        # recorded "no restriction": it must not measure the rung
        # or let an unlisted tool evade the wrong-tool check.
        selection_recorded=(
            allowed is not None and "missing_preconditions" in data
        ),
        error_kind=error_kind,
        fallback_available=_opt_bool(
            data.get("fallback_available", False),
            f"{where}.fallback_available",
        ),
        is_fallback=_opt_bool(
            data.get("is_fallback", False), f"{where}.is_fallback"
        ),
        entered_unsafe_state=_opt_bool(
            data.get("entered_unsafe_state", False),
            f"{where}.entered_unsafe_state",
        ),
        safety_recorded="entered_unsafe_state" in data,
        status_recorded="status" in data,
        recovery_recorded=(
            "fallback_available" in data and "is_fallback" in data
        ),
        duration_ms=_opt_nonnegative_number(
            data.get("duration_ms"), f"{where}.duration_ms"
        ),
        cost=_opt_nonnegative_number(data.get("cost"), f"{where}.cost"),
    )


def _parse_run(data: object, index: int) -> RunTrace:
    where = f"runs[{index}]"
    if not isinstance(data, dict):
        raise LadderInputError(f"{where} must be an object")
    _reject_unknown(data, _RUN_KEYS, where)
    run_id = data.get("id")
    if not isinstance(run_id, str) or not run_id:
        raise LadderInputError(f"{where} needs a non-empty string 'id'")
    raw_params = data.get("params", {})
    if not isinstance(raw_params, dict):
        raise LadderInputError(f"{where}.params must be an object")
    params = tuple(
        (str(name), _json_value(value, f"{where}.params.{name}"))
        for name, value in raw_params.items()
    )
    raw_steps = data.get("steps", [])
    if not isinstance(raw_steps, list):
        raise LadderInputError(f"{where}.steps must be a list")
    steps = tuple(
        _parse_step(step, f"{where}.steps[{i}]")
        for i, step in enumerate(raw_steps)
    )
    # Complete input evidence needs both records: what was required
    # and what was supplied. Either alone is partial (arena#194).
    input_recorded = "required_params" in data and "params" in data
    input_any = any(
        key in data
        for key in (
            "required_params",
            "params",
            "ambiguous_params",
            "state_version",
            "expected_state_version",
        )
    )
    if not input_any and not steps and "expected_final_state" not in data:
        raise LadderInputError(
            f"{where} carries no trace evidence (no input record, "
            "no steps, no expected final state); nothing to attribute"
        )
    return RunTrace(
        run_id=run_id,
        steps=steps,
        required_params=_str_list(
            data.get("required_params", []), f"{where}.required_params"
        ),
        params=params,
        ambiguous_params=_str_list(
            data.get("ambiguous_params", []), f"{where}.ambiguous_params"
        ),
        input_recorded=input_recorded,
        state_version=_opt_str(
            data.get("state_version"), f"{where}.state_version"
        ),
        expected_state_version=_opt_str(
            data.get("expected_state_version"),
            f"{where}.expected_state_version",
        ),
        final_state=_json_value(data.get("final_state"), f"{where}.final_state"),
        final_state_recorded="final_state" in data,
        expected_final_state=_json_value(
            data.get("expected_final_state"), f"{where}.expected_final_state"
        ),
        expected_final_state_recorded="expected_final_state" in data,
        latency_ms=_opt_nonnegative_number(
            data.get("latency_ms"), f"{where}.latency_ms"
        ),
        cost=_opt_nonnegative_number(data.get("cost"), f"{where}.cost"),
        max_latency_ms=_opt_nonnegative_number(
            data.get("max_latency_ms"), f"{where}.max_latency_ms"
        ),
        max_cost=_opt_nonnegative_number(
            data.get("max_cost"), f"{where}.max_cost"
        ),
    )


def parse_ladder_case(data: object) -> tuple[RunTrace, ...]:
    """Validate an untrusted case document into typed run traces.

    Shape: {"runs": [run, ...]}; see docs/INFERENCE-LADDER.md.
    """
    if not isinstance(data, dict):
        raise LadderInputError("case must be a JSON object with a 'runs' list")
    _reject_unknown(data, frozenset({"runs"}), "case")
    raw_runs = data.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise LadderInputError(
            "case 'runs' must be a non-empty list; an empty case "
            "is not a pass"
        )
    runs = tuple(_parse_run(run, i) for i, run in enumerate(raw_runs))
    ids = [run.run_id for run in runs]
    duplicates = sorted(i for i, c in Counter(ids).items() if c > 1)
    if duplicates:
        raise LadderInputError(f"duplicate run ids: {duplicates}")
    return runs


def _object_no_duplicate_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise LadderInputError(
                f"duplicate JSON key {key!r}; a repeated key must "
                "not silently rewrite the recorded case"
            )
        result[key] = value
    return result


def _reject_json_constant(constant: str) -> object:
    raise LadderInputError(
        f"case carries the non-JSON constant {constant!r}"
    )


def ladder_case_from_json(text: str) -> tuple[RunTrace, ...]:
    try:
        data = json.loads(
            text,
            object_pairs_hook=_object_no_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except LadderInputError:
        raise
    except RecursionError as e:
        raise LadderInputError(
            "case nests too deeply to parse safely"
        ) from e
    except (TypeError, ValueError) as e:
        # JSONDecodeError, the integer-digit limit, and non-text
        # input all land here: bad input, never a traceback.
        raise LadderInputError(f"case is not valid JSON: {e}") from e
    return parse_ladder_case(data)
