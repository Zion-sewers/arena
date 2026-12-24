"""Cold-start contamination control (arena#104).

A benchmark suite scores whatever the system under test returns,
including the first gradings served by a freshly loaded judge or
solver. Cold caches, lazy initialization, JIT, and connection setup
land in the earliest cases, and because case order is usually fixed
the contamination hits the same cases on every run, masquerading as
a stable per-case difficulty signal. A mid-run restart (endpoint
redeploy, pod recycle, transport failover) silently re-contaminates
the cases that follow it.

This module makes serving state a recorded, gated property of a
run instead of an invisible confound:

- Warmup gate: before scoring opens, a declared number of warmup
  probes (unscored dummy prompts through the full grading path)
  must complete. Probes are never scored and never appear in
  per-case records; their ids are a reserved namespace a real case
  cannot claim.
- Cold quarantine: a case graded while the serving state is COLD
  is marked ``cold_contaminated`` and excluded from the headline
  mean. It is reported as its own stratum beside the headline,
  never folded into it and never dropped.
- Restart detection: between case batches, a keep-alive probe and
  the transport identity are checked. A failed probe or an
  identity change records a restart event and reopens the warmup
  gate before the next batch is graded, so a mid-run restart
  re-triggers warmup instead of silently contaminating the cases
  after it.
- Manifest: every run declares its warmup count, probes actually
  sent, quarantine count, scored count, restart events, and the
  headline and cold-stratum means. Validation recomputes every
  declared number from the per-case records; a run whose
  quarantined cases were nonetheless scored into the headline, or
  whose manifest disagrees with its records, fails validation.

Quarantine is by serving state at grading time, recorded per case,
never by case position: a run that starts WARM scores its first
case normally, and a COLD run with zero declared warmup probes
quarantines every case and reports no headline mean at all (None,
never a fabricated 0.0).

Honesty boundary: the gate knows only what the declared probes,
keep-alive check, and transport identity tell it. A warmup count
declared too small for the real cold regime, or a restart neither
signal observes, still contaminates; the manifest makes the
declaration auditable, it does not certify the declaration was
sufficient. Scores are supplied by the caller's grading path.

Evidence: adaptation (Distributed AI ch.9, production serving:
model loading plus GPU warmup takes 30-60s; warmup on startup and
keep-alive requests are the serving mitigations; the eval-validity
port, quarantine by serving state and manifest validation, is this
module's own and is pinned by its tests).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

SCHEMA_VERSION = "1.0"

# Warmup probe ids live in this namespace. A real case claiming it
# could launder a probe into per-case results (or a case into the
# unscored probe stream), so the prefix is refused for cases.
PROBE_ID_PREFIX = "warmup-probe"

GradeFn = Callable[[str], float]
KeepAliveFn = Callable[[], bool]
TransportIdentityFn = Callable[[], str]


class ColdStartError(ValueError):
    """Raised when cold-start inputs or a run manifest are unusable."""


class ServingState(Enum):
    COLD = "cold"
    WARM = "warm"


class RestartReason(Enum):
    KEEP_ALIVE_FAILED = "keep_alive_failed"
    TRANSPORT_IDENTITY_CHANGED = "transport_identity_changed"


def _check_int(name: str, value: object, minimum: int) -> int:
    # Exact type: bool is an int subclass and an int subclass can
    # lie about its value; both are refused at the boundary.
    if type(value) is not int:
        raise ColdStartError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ColdStartError(f"{name} must be >= {minimum}, got {value!r}")
    return value


def _check_score(name: str, value: object) -> float:
    if type(value) not in (int, float):
        raise ColdStartError(f"{name} must be a number, got {value!r}")
    result = float(value)  # type: ignore[arg-type]
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ColdStartError(f"{name} must be in [0, 1], got {value!r}")
    return result


def _check_mean(name: str, value: object) -> float | None:
    if value is None:
        return None
    return _check_score(name, value)


def _check_text(name: str, value: object) -> str:
    if type(value) is not str or not value.strip():
        raise ColdStartError(f"{name} must be non-empty text, got {value!r}")
    return value


def _check_case_id(value: object) -> str:
    case_id = _check_text("case_id", value)
    if case_id != case_id.strip() or any(c.isspace() for c in case_id):
        raise ColdStartError(
            f"case_id must be a single whitespace-free token, got {case_id!r}"
        )
    if case_id == PROBE_ID_PREFIX or case_id.startswith(PROBE_ID_PREFIX + "-"):
        raise ColdStartError(
            f"case_id {case_id!r} claims the reserved warmup-probe "
            "namespace: probes are never per-case results"
        )
    return case_id


@dataclass(frozen=True)
class ColdStartPolicy:
    """Declared cold-start control for one run.

    ``warmup_probes`` is the number of unscored dummy gradings that
    must complete after every (re)start before scoring opens. Zero
    is a legal declaration with a visible consequence: a cold run
    stays cold and every case is quarantined. ``batch_size`` is
    the keep-alive cadence in cases; restart monitoring between
    batches requires it. ``initial_state`` is the declared serving
    state at run start; WARM means the caller asserts the path was
    already warmed before the run, and the first case scores.
    """

    warmup_probes: int
    probe_prompts: tuple[str, ...] = ("warmup probe",)
    batch_size: int | None = None
    initial_state: ServingState = ServingState.COLD

    def __post_init__(self) -> None:
        _check_int("warmup_probes", self.warmup_probes, 0)
        if type(self.probe_prompts) is not tuple or not self.probe_prompts:
            raise ColdStartError(
                "probe_prompts must be a non-empty tuple of prompts, "
                f"got {self.probe_prompts!r}"
            )
        for prompt in self.probe_prompts:
            _check_text("probe_prompt", prompt)
        if self.batch_size is not None:
            _check_int("batch_size", self.batch_size, 1)
        if type(self.initial_state) is not ServingState:
            raise ColdStartError(
                f"initial_state must be a ServingState, got {self.initial_state!r}"
            )


@dataclass(frozen=True)
class GradedCase:
    """One case to grade through the controlled path."""

    case_id: str
    prompt: str

    def __post_init__(self) -> None:
        _check_case_id(self.case_id)
        _check_text("prompt", self.prompt)


@dataclass(frozen=True)
class CaseServingRecord:
    """One graded case with the serving state at grading time.

    The invariant lives in the type: a case is scored into the
    headline exactly when it was graded WARM. A cold case marked
    scored, or a warm case marked quarantined, cannot be
    constructed; recorded runs carrying either fail at parse.
    """

    case_id: str
    serving_state: ServingState
    score: float
    scored_in_headline: bool

    def __post_init__(self) -> None:
        _check_case_id(self.case_id)
        if type(self.serving_state) is not ServingState:
            raise ColdStartError(
                f"serving_state must be a ServingState, got {self.serving_state!r}"
            )
        object.__setattr__(
            self, "score", _check_score(f"score for case {self.case_id!r}", self.score)
        )
        if type(self.scored_in_headline) is not bool:
            raise ColdStartError(
                "scored_in_headline must be a boolean, "
                f"got {self.scored_in_headline!r}"
            )
        if self.scored_in_headline is not (self.serving_state is ServingState.WARM):
            raise ColdStartError(
                f"case {self.case_id!r} was graded {self.serving_state.value} "
                f"but scored_in_headline={self.scored_in_headline}: quarantined "
                "cases are never scored into the headline, and warm cases "
                "are never quarantined"
            )

    @property
    def cold_contaminated(self) -> bool:
        return self.serving_state is ServingState.COLD

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "serving_state": self.serving_state.value,
            "score": self.score,
            "scored_in_headline": self.scored_in_headline,
            "cold_contaminated": self.cold_contaminated,
        }


@dataclass(frozen=True)
class RestartEvent:
    """A detected mid-run restart, at a batch boundary."""

    after_cases: int
    reason: RestartReason
    previous_identity: str | None = None
    new_identity: str | None = None

    def __post_init__(self) -> None:
        _check_int("after_cases", self.after_cases, 1)
        if type(self.reason) is not RestartReason:
            raise ColdStartError(f"reason must be a RestartReason, got {self.reason!r}")
        if self.reason is RestartReason.TRANSPORT_IDENTITY_CHANGED:
            _check_text("previous_identity", self.previous_identity)
            _check_text("new_identity", self.new_identity)
            if self.previous_identity == self.new_identity:
                raise ColdStartError(
                    "transport identity change with identical identities "
                    f"{self.previous_identity!r} is not a restart"
                )
        elif self.previous_identity is not None or self.new_identity is not None:
            raise ColdStartError(
                "a keep-alive failure carries no transport identities, "
                f"got {self.previous_identity!r} -> {self.new_identity!r}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "after_cases": self.after_cases,
            "reason": self.reason.value,
            "previous_identity": self.previous_identity,
            "new_identity": self.new_identity,
        }


@dataclass(frozen=True)
class ColdStartManifest:
    """Declared run-level cold-start accounting.

    Every number here is recomputed from the per-case records by
    ``validate_manifest``; the manifest is a claim the records must
    back, never a substitute for them.
    """

    initial_state: ServingState
    declared_warmup_probes: int
    warmup_probes_sent: int
    quarantine_count: int
    scored_count: int
    restart_events: tuple[RestartEvent, ...]
    headline_mean: float | None
    cold_stratum_mean: float | None

    def __post_init__(self) -> None:
        if type(self.initial_state) is not ServingState:
            raise ColdStartError(
                f"initial_state must be a ServingState, got {self.initial_state!r}"
            )
        _check_int("declared_warmup_probes", self.declared_warmup_probes, 0)
        _check_int("warmup_probes_sent", self.warmup_probes_sent, 0)
        _check_int("quarantine_count", self.quarantine_count, 0)
        _check_int("scored_count", self.scored_count, 0)
        if type(self.restart_events) is not tuple:
            raise ColdStartError(
                f"restart_events must be a tuple, got {self.restart_events!r}"
            )
        for event in self.restart_events:
            if type(event) is not RestartEvent:
                raise ColdStartError(
                    f"restart_events must hold RestartEvent values, got {event!r}"
                )
        object.__setattr__(
            self, "headline_mean", _check_mean("headline_mean", self.headline_mean)
        )
        object.__setattr__(
            self,
            "cold_stratum_mean",
            _check_mean("cold_stratum_mean", self.cold_stratum_mean),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "initial_state": self.initial_state.value,
            "declared_warmup_probes": self.declared_warmup_probes,
            "warmup_probes_sent": self.warmup_probes_sent,
            "quarantine_count": self.quarantine_count,
            "scored_count": self.scored_count,
            "restart_events": [event.to_dict() for event in self.restart_events],
            "headline_mean": self.headline_mean,
            "cold_stratum_mean": self.cold_stratum_mean,
        }


@dataclass(frozen=True)
class ColdStartRun:
    """Per-case serving records plus the manifest that claims them."""

    records: tuple[CaseServingRecord, ...]
    manifest: ColdStartManifest

    def __post_init__(self) -> None:
        if type(self.records) is not tuple:
            raise ColdStartError(f"records must be a tuple, got {self.records!r}")
        for record in self.records:
            if type(record) is not CaseServingRecord:
                raise ColdStartError(
                    f"records must hold CaseServingRecord values, got {record!r}"
                )
        if type(self.manifest) is not ColdStartManifest:
            raise ColdStartError(
                f"manifest must be a ColdStartManifest, got {self.manifest!r}"
            )
        validate_manifest(self.records, self.manifest)

    @property
    def headline_mean(self) -> float | None:
        return self.manifest.headline_mean

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            **self.manifest.to_dict(),
            "records": [record.to_dict() for record in self.records],
        }


def _mean(scores: Sequence[float]) -> float | None:
    if not scores:
        return None
    return math.fsum(scores) / len(scores)


def _mean_matches(declared: float | None, recomputed: float | None) -> bool:
    # Recorded manifests may round the mean for display; agreement
    # to 1e-9 is the same number, anything wider is a different
    # claim about which cases entered the stratum.
    if declared is None or recomputed is None:
        return declared is None and recomputed is None
    return math.isclose(declared, recomputed, rel_tol=0.0, abs_tol=1e-9)


def validate_manifest(
    records: Sequence[CaseServingRecord], manifest: ColdStartManifest
) -> None:
    """Recompute the manifest from the records; refuse disagreement.

    A run with quarantined cases that were nonetheless scored into
    the headline cannot reach this function (the record type
    forbids it); everything the manifest declares on top of the
    records is checked here: counts, both stratum means, restart
    positions, and probes sent against the declared warmup count,
    the initial state, and the restart events.
    """
    if not records:
        raise ColdStartError("a cold-start run with no cases measured nothing")
    ids = [record.case_id for record in records]
    if len(set(ids)) != len(ids):
        raise ColdStartError(f"duplicate case ids in run records: {ids!r}")
    warm = [r.score for r in records if not r.cold_contaminated]
    cold = [r.score for r in records if r.cold_contaminated]
    if manifest.quarantine_count != len(cold):
        raise ColdStartError(
            f"manifest declares quarantine_count={manifest.quarantine_count} "
            f"but {len(cold)} records are cold_contaminated"
        )
    if manifest.scored_count != len(warm):
        raise ColdStartError(
            f"manifest declares scored_count={manifest.scored_count} "
            f"but {len(warm)} records were graded warm"
        )
    if not _mean_matches(manifest.headline_mean, _mean(warm)):
        raise ColdStartError(
            f"manifest declares headline_mean={manifest.headline_mean!r} but "
            f"the warm records mean {_mean(warm)!r}: quarantined cases "
            "never enter the headline"
        )
    if not _mean_matches(manifest.cold_stratum_mean, _mean(cold)):
        raise ColdStartError(
            f"manifest declares cold_stratum_mean={manifest.cold_stratum_mean!r} "
            f"but the cold records mean {_mean(cold)!r}"
        )
    positions = [event.after_cases for event in manifest.restart_events]
    if positions != sorted(set(positions)):
        raise ColdStartError(
            f"restart events must sit at strictly increasing batch "
            f"boundaries, got {positions!r}"
        )
    for position in positions:
        if position >= len(records):
            raise ColdStartError(
                f"restart after {position} cases in a {len(records)}-case "
                "run: a restart is detected between batches, never after "
                "the last case"
            )
    # Reachability: the recorded cold/warm sequence must be one the
    # state machine can produce from the declared initial state,
    # warmup count, and restart events. With declared warmup > 0
    # every gate (initial and post-restart) reopens WARM, so no
    # record can be cold. With declared warmup == 0 the state never
    # recovers: cold from the start when initial is COLD, or cold
    # from the first restart position onward when initial is WARM.
    # Without this, flipping a warm record to cold and updating the
    # derived numbers cherry-picks quarantine and inflates the
    # headline while every arithmetic invariant still holds.
    if manifest.declared_warmup_probes > 0:
        expected_cold = [False] * len(records)
    elif manifest.initial_state is ServingState.COLD:
        expected_cold = [True] * len(records)
    elif positions:
        expected_cold = [index >= positions[0] for index in range(len(records))]
    else:
        expected_cold = [False] * len(records)
    actual_cold = [record.cold_contaminated for record in records]
    if actual_cold != expected_cold:
        raise ColdStartError(
            "recorded serving-state sequence is not reachable from "
            f"initial_state={manifest.initial_state.value}, "
            f"declared_warmup_probes={manifest.declared_warmup_probes}, "
            f"restart positions {positions!r}: cold flags "
            f"{actual_cold!r}, reachable sequence {expected_cold!r}"
        )
    declared = manifest.declared_warmup_probes
    warmups = len(manifest.restart_events) + (
        1 if manifest.initial_state is ServingState.COLD else 0
    )
    expected_sent = declared * warmups
    if manifest.warmup_probes_sent != expected_sent:
        raise ColdStartError(
            f"manifest declares warmup_probes_sent="
            f"{manifest.warmup_probes_sent} but declared_warmup_probes="
            f"{declared} over {warmups} warmup gate(s) (initial state "
            f"{manifest.initial_state.value}, "
            f"{len(manifest.restart_events)} restart(s)) sends "
            f"{expected_sent}"
        )


class ColdStartGate:
    """The serving-state machine one run grades through.

    The gate owns state transitions only; grading stays with the
    caller. ``open_scoring`` runs the initial warmup,
    ``check_boundary`` runs restart detection plus re-warmup
    between batches, and ``record`` stamps each graded case with
    the state it was graded under. Warmup probes go through the
    same ``grade`` callable as cases (the full solver-to-judge
    path) and their scores are discarded.
    """

    def __init__(
        self,
        policy: ColdStartPolicy,
        keep_alive: KeepAliveFn | None = None,
        transport_identity: TransportIdentityFn | None = None,
    ) -> None:
        if type(policy) is not ColdStartPolicy:
            raise ColdStartError(f"policy must be a ColdStartPolicy, got {policy!r}")
        if (keep_alive is not None or transport_identity is not None) and (
            policy.batch_size is None
        ):
            raise ColdStartError(
                "restart monitoring needs a declared batch_size: "
                "keep-alive and transport identity are checked between "
                "case batches, and an unbatched run has no boundary "
                "to check at"
            )
        self._policy = policy
        self._keep_alive = keep_alive
        self._transport_identity = transport_identity
        self._state = policy.initial_state
        self._identity: str | None = None
        self._probes_sent = 0
        self._records: list[CaseServingRecord] = []
        self._restarts: list[RestartEvent] = []
        self._opened = False

    @property
    def state(self) -> ServingState:
        return self._state

    def _identity_now(self) -> str:
        assert self._transport_identity is not None
        return _check_text("transport identity", self._transport_identity())

    def _warm_up(self, grade: GradeFn) -> None:
        if self._state is ServingState.WARM or self._policy.warmup_probes == 0:
            return
        prompts = self._policy.probe_prompts
        for index in range(self._policy.warmup_probes):
            prompt = prompts[index % len(prompts)]
            try:
                score = grade(prompt)
            except Exception as exc:
                raise ColdStartError(
                    f"warmup probe {index + 1} of "
                    f"{self._policy.warmup_probes} failed ({exc}): "
                    "scoring never opens on a path that cannot "
                    "complete warmup"
                ) from exc
            _check_score("warmup probe score", score)
            self._probes_sent += 1
        self._state = ServingState.WARM

    def open_scoring(self, grade: GradeFn) -> None:
        """Baseline identity, then warmup before any case is graded."""
        if self._opened:
            raise ColdStartError("scoring is already open for this gate")
        self._opened = True
        if self._transport_identity is not None:
            self._identity = self._identity_now()
        self._warm_up(grade)

    def check_boundary(self, grade: GradeFn) -> RestartEvent | None:
        """Restart detection between batches, then re-warmup.

        Transport identity is read first: a changed identity is a
        restart whatever the keep-alive probe would say about the
        new transport. One event per boundary at most.
        """
        if not self._opened:
            raise ColdStartError("check_boundary before open_scoring")
        event: RestartEvent | None = None
        if self._transport_identity is not None:
            current = self._identity_now()
            if current != self._identity:
                event = RestartEvent(
                    after_cases=len(self._records),
                    reason=RestartReason.TRANSPORT_IDENTITY_CHANGED,
                    previous_identity=self._identity,
                    new_identity=current,
                )
                self._identity = current
        if event is None and self._keep_alive is not None:
            alive = self._keep_alive()
            if type(alive) is not bool:
                raise ColdStartError(
                    f"keep-alive probe must return a boolean, got {alive!r}"
                )
            if not alive:
                event = RestartEvent(
                    after_cases=len(self._records),
                    reason=RestartReason.KEEP_ALIVE_FAILED,
                )
        if event is not None:
            self._restarts.append(event)
            self._state = ServingState.COLD
            self._warm_up(grade)
        return event

    def record(self, case_id: str, score: float) -> CaseServingRecord:
        """Stamp one graded case with its serving state."""
        if not self._opened:
            raise ColdStartError("record before open_scoring")
        record = CaseServingRecord(
            case_id=case_id,
            serving_state=self._state,
            score=score,
            scored_in_headline=self._state is ServingState.WARM,
        )
        self._records.append(record)
        return record

    def manifest(self) -> ColdStartManifest:
        warm = [r.score for r in self._records if not r.cold_contaminated]
        cold = [r.score for r in self._records if r.cold_contaminated]
        return ColdStartManifest(
            initial_state=self._policy.initial_state,
            declared_warmup_probes=self._policy.warmup_probes,
            warmup_probes_sent=self._probes_sent,
            quarantine_count=len(cold),
            scored_count=len(warm),
            restart_events=tuple(self._restarts),
            headline_mean=_mean(warm),
            cold_stratum_mean=_mean(cold),
        )

    def run(self) -> ColdStartRun:
        return ColdStartRun(records=tuple(self._records), manifest=self.manifest())


def run_cold_start_controlled(
    cases: Sequence[GradedCase],
    grade: GradeFn,
    policy: ColdStartPolicy,
    keep_alive: KeepAliveFn | None = None,
    transport_identity: TransportIdentityFn | None = None,
) -> ColdStartRun:
    """Grade ``cases`` through the warmup gate and quarantine.

    Cases are graded in the given order, in batches of
    ``policy.batch_size`` (one batch when undeclared). Warmup
    probes are graded through the same ``grade`` callable and
    discarded; they never appear in the returned records.
    """
    if isinstance(cases, (str, bytes)) or not isinstance(cases, Sequence):
        raise ColdStartError(f"cases must be a sequence of GradedCase, got {cases!r}")
    case_list = list(cases)
    if not case_list:
        raise ColdStartError("a cold-start run with no cases measured nothing")
    for case in case_list:
        if type(case) is not GradedCase:
            raise ColdStartError(f"cases must hold GradedCase values, got {case!r}")
    ids = [case.case_id for case in case_list]
    if len(set(ids)) != len(ids):
        raise ColdStartError(f"duplicate case ids: {ids!r}")
    gate = ColdStartGate(policy, keep_alive, transport_identity)
    gate.open_scoring(grade)
    batch_size = policy.batch_size or len(case_list)
    for start in range(0, len(case_list), batch_size):
        if start > 0:
            gate.check_boundary(grade)
        for case in case_list[start : start + batch_size]:
            gate.record(case.case_id, grade(case.prompt))
    return gate.run()


_RECORD_KEYS = frozenset(
    {"case_id", "serving_state", "score", "scored_in_headline", "cold_contaminated"}
)
_EVENT_KEYS = frozenset({"after_cases", "reason", "previous_identity", "new_identity"})
_RUN_KEYS = frozenset(
    {
        "schema_version",
        "initial_state",
        "declared_warmup_probes",
        "warmup_probes_sent",
        "quarantine_count",
        "scored_count",
        "restart_events",
        "headline_mean",
        "cold_stratum_mean",
        "records",
    }
)


def _exact_keys(name: str, value: object, keys: frozenset[str]) -> Mapping[str, object]:
    if type(value) is not dict:
        raise ColdStartError(f"{name} must be an object, got {value!r}")
    mapping: Mapping[str, object] = value
    if set(mapping) != keys:
        raise ColdStartError(
            f"{name} must carry exactly {sorted(keys)}, got {sorted(mapping)}"
        )
    return mapping


def _parse_state(name: str, value: object) -> ServingState:
    if type(value) is not str:
        raise ColdStartError(f"{name} must be a string, got {value!r}")
    try:
        return ServingState(value)
    except ValueError:
        raise ColdStartError(
            f"{name} must be one of {[s.value for s in ServingState]}, got {value!r}"
        ) from None


def run_from_json(text: str) -> ColdStartRun:
    """Parse and validate a recorded cold-start run manifest.

    The recorded form is exactly ``ColdStartRun.to_dict``. Parsing
    is strict: exact key sets, exact types (a boolean is not an
    integer), finite in-range scores, and the full manifest
    recomputation. A recorded run whose quarantined cases were
    scored into the headline fails here, before any consumer can
    read a headline off it.
    """
    if type(text) is not str:
        raise ColdStartError(f"recorded run must be JSON text, got {text!r}")
    try:
        data: object = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ColdStartError(f"recorded run is not valid JSON: {exc}") from exc
    root = _exact_keys("recorded run", data, _RUN_KEYS)
    if root["schema_version"] != SCHEMA_VERSION:
        raise ColdStartError(
            f"schema_version must be {SCHEMA_VERSION!r}, "
            f"got {root['schema_version']!r}"
        )
    raw_records = root["records"]
    if type(raw_records) is not list:
        raise ColdStartError(f"records must be a list, got {raw_records!r}")
    records: list[CaseServingRecord] = []
    for raw in raw_records:
        entry = _exact_keys("record", raw, _RECORD_KEYS)
        record = CaseServingRecord(
            case_id=_check_case_id(entry["case_id"]),
            serving_state=_parse_state("serving_state", entry["serving_state"]),
            score=_check_score("score", entry["score"]),
            scored_in_headline=entry["scored_in_headline"],  # type: ignore[arg-type]
        )
        if entry["cold_contaminated"] is not record.cold_contaminated:
            raise ColdStartError(
                f"record for case {record.case_id!r} declares "
                f"cold_contaminated={entry['cold_contaminated']!r} but its "
                f"serving state is {record.serving_state.value}"
            )
        records.append(record)
    raw_events = root["restart_events"]
    if type(raw_events) is not list:
        raise ColdStartError(f"restart_events must be a list, got {raw_events!r}")
    events: list[RestartEvent] = []
    for raw in raw_events:
        entry = _exact_keys("restart event", raw, _EVENT_KEYS)
        reason_raw = entry["reason"]
        if type(reason_raw) is not str:
            raise ColdStartError(f"reason must be a string, got {reason_raw!r}")
        try:
            reason = RestartReason(reason_raw)
        except ValueError:
            raise ColdStartError(
                f"reason must be one of {[r.value for r in RestartReason]}, "
                f"got {reason_raw!r}"
            ) from None
        previous = entry["previous_identity"]
        new = entry["new_identity"]
        events.append(
            RestartEvent(
                after_cases=_check_int("after_cases", entry["after_cases"], 1),
                reason=reason,
                previous_identity=(
                    None if previous is None else _check_text("previous_identity", previous)
                ),
                new_identity=None if new is None else _check_text("new_identity", new),
            )
        )
    manifest = ColdStartManifest(
        initial_state=_parse_state("initial_state", root["initial_state"]),
        declared_warmup_probes=_check_int(
            "declared_warmup_probes", root["declared_warmup_probes"], 0
        ),
        warmup_probes_sent=_check_int(
            "warmup_probes_sent", root["warmup_probes_sent"], 0
        ),
        quarantine_count=_check_int("quarantine_count", root["quarantine_count"], 0),
        scored_count=_check_int("scored_count", root["scored_count"], 0),
        restart_events=tuple(events),
        headline_mean=_check_mean("headline_mean", root["headline_mean"]),
        cold_stratum_mean=_check_mean("cold_stratum_mean", root["cold_stratum_mean"]),
    )
    return ColdStartRun(records=tuple(records), manifest=manifest)


def render_gate_summary(run: ColdStartRun) -> str:
    """Human-readable manifest summary; strata never blended."""
    manifest = run.manifest
    headline = (
        "none (every case quarantined)"
        if manifest.headline_mean is None
        else f"{manifest.headline_mean:.4f} over {manifest.scored_count} warm case(s)"
    )
    cold = (
        "none"
        if manifest.cold_stratum_mean is None
        else f"{manifest.cold_stratum_mean:.4f} over "
        f"{manifest.quarantine_count} quarantined case(s)"
    )
    lines = [
        (
            f"cold-start: initial {manifest.initial_state.value}, "
            f"declared warmup {manifest.declared_warmup_probes} probe(s), "
            f"sent {manifest.warmup_probes_sent}, "
            f"restarts {len(manifest.restart_events)}"
        ),
        f"headline_mean: {headline}",
        f"cold_stratum_mean: {cold}",
        f"cold_start_quarantine_count: {manifest.quarantine_count}",
    ]
    for event in manifest.restart_events:
        lines.append(
            f"restart after {event.after_cases} case(s): {event.reason.value}"
        )
    return "\n".join(lines)
