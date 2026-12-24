"""Cold-start contamination control (arena#104).

Adversarial core: a judge whose first 3 gradings after each
(re)start are degraded. The naive harness reports a mean biased
low by startup; the gated harness reports the true steady-state
mean with the degraded gradings spent on unscored warmup probes,
including across a mid-run restart. Quarantine is by serving state
at grading time, never by case position, and a recorded manifest
whose quarantined cases were scored into the headline fails
validation.
"""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.cold_start import (
    CaseServingRecord,
    ColdStartError,
    ColdStartManifest,
    ColdStartPolicy,
    GradedCase,
    RestartEvent,
    RestartReason,
    ServingState,
    run_cold_start_controlled,
    run_from_json,
    validate_manifest,
)
from agenteval_bench.engine import EvalRunner
from agenteval_bench.models import EvalCase, EvalSuite, ExpectedOutput

STEADY = 0.9
DEGRADED = 0.3
COLD_GRADINGS = 3


class DegradingJudge:
    """First 3 gradings after each (re)start score DEGRADED."""

    def __init__(self) -> None:
        self.since_start = 0
        self.graded: list[str] = []

    def restart(self) -> None:
        self.since_start = 0

    def grade(self, prompt: str) -> float:
        self.graded.append(prompt)
        self.since_start += 1
        return DEGRADED if self.since_start <= COLD_GRADINGS else STEADY


def _cases(n: int = 10) -> list[GradedCase]:
    return [GradedCase(f"case-{i}", f"prompt {i}") for i in range(n)]


def test_naive_harness_mean_is_biased_low_by_startup() -> None:
    judge = DegradingJudge()
    cases = _cases()
    naive_mean = sum(judge.grade(c.prompt) for c in cases) / len(cases)
    # 3 degraded + 7 steady: startup masquerades as quality.
    assert naive_mean == pytest.approx((3 * DEGRADED + 7 * STEADY) / 10)
    assert naive_mean < STEADY


def test_warmup_gate_reports_true_steady_state_mean() -> None:
    judge = DegradingJudge()
    run = run_cold_start_controlled(
        _cases(), judge.grade, ColdStartPolicy(warmup_probes=COLD_GRADINGS)
    )
    assert run.headline_mean == pytest.approx(STEADY)
    assert run.manifest.quarantine_count == 0
    assert run.manifest.warmup_probes_sent == COLD_GRADINGS
    assert all(r.serving_state is ServingState.WARM for r in run.records)


def test_warmup_probes_never_scored_or_in_per_case_results() -> None:
    judge = DegradingJudge()
    run = run_cold_start_controlled(
        _cases(),
        judge.grade,
        ColdStartPolicy(warmup_probes=3, probe_prompts=("probe-a", "probe-b")),
    )
    assert [r.case_id for r in run.records] == [c.case_id for c in _cases()]
    # Probes went through the full grading path, cycling prompts.
    assert judge.graded[:3] == ["probe-a", "probe-b", "probe-a"]
    with pytest.raises(ColdStartError, match="reserved warmup-probe"):
        GradedCase("warmup-probe-1", "prompt")


def test_mid_run_restart_rewarms_instead_of_contaminating() -> None:
    judge = DegradingJudge()
    boundaries = iter([True, False, True])

    def keep_alive() -> bool:
        alive = next(boundaries)
        if not alive:
            judge.restart()
        return alive

    run = run_cold_start_controlled(
        _cases(),
        judge.grade,
        ColdStartPolicy(warmup_probes=COLD_GRADINGS, batch_size=3),
        keep_alive=keep_alive,
    )
    assert run.headline_mean == pytest.approx(STEADY)
    assert run.manifest.quarantine_count == 0
    assert run.manifest.warmup_probes_sent == 2 * COLD_GRADINGS
    (event,) = run.manifest.restart_events
    assert event.reason is RestartReason.KEEP_ALIVE_FAILED
    assert event.after_cases == 6


def test_transport_identity_change_is_a_restart() -> None:
    judge = DegradingJudge()
    identities = iter(["pod-a", "pod-b", "pod-b"])

    restarted = False

    def identity() -> str:
        nonlocal restarted
        current = next(identities)
        if current == "pod-b" and not restarted:
            restarted = True
            judge.restart()
        return current

    run = run_cold_start_controlled(
        _cases(9),
        judge.grade,
        ColdStartPolicy(warmup_probes=COLD_GRADINGS, batch_size=3),
        transport_identity=identity,
    )
    assert run.headline_mean == pytest.approx(STEADY)
    (event,) = run.manifest.restart_events
    assert event.reason is RestartReason.TRANSPORT_IDENTITY_CHANGED
    assert event.previous_identity == "pod-a"
    assert event.new_identity == "pod-b"
    assert event.after_cases == 3


def test_quarantine_is_by_serving_state_not_position() -> None:
    # Warm run: the first case scores normally.
    judge = DegradingJudge()
    judge.since_start = COLD_GRADINGS
    run = run_cold_start_controlled(
        _cases(),
        judge.grade,
        ColdStartPolicy(warmup_probes=3, initial_state=ServingState.WARM),
    )
    assert run.records[0].scored_in_headline
    assert run.manifest.warmup_probes_sent == 0
    assert run.headline_mean == pytest.approx(STEADY)

    # Cold run, zero declared warmup: every case quarantined,
    # headline is None, cold stratum reported separately.
    judge = DegradingJudge()
    run = run_cold_start_controlled(
        _cases(), judge.grade, ColdStartPolicy(warmup_probes=0)
    )
    assert run.headline_mean is None
    assert run.manifest.quarantine_count == 10
    assert run.manifest.cold_stratum_mean == pytest.approx(
        (3 * DEGRADED + 7 * STEADY) / 10
    )
    assert all(r.cold_contaminated for r in run.records)


def test_restart_with_zero_warmup_quarantines_later_batches() -> None:
    # Declared warm start, zero warmup, keep-alive fails: cases
    # after the restart are cold-served and quarantined, the warm
    # headline keeps only the pre-restart cases.
    judge = DegradingJudge()
    judge.since_start = COLD_GRADINGS
    boundaries = iter([False, True])

    def keep_alive() -> bool:
        alive = next(boundaries)
        if not alive:
            judge.restart()
        return alive

    run = run_cold_start_controlled(
        _cases(9),
        judge.grade,
        ColdStartPolicy(
            warmup_probes=0, batch_size=3, initial_state=ServingState.WARM
        ),
        keep_alive=keep_alive,
    )
    assert run.manifest.scored_count == 3
    assert run.manifest.quarantine_count == 6
    assert run.headline_mean == pytest.approx(STEADY)
    assert run.manifest.cold_stratum_mean == pytest.approx(
        (3 * DEGRADED + 3 * STEADY) / 6
    )


def test_cold_record_cannot_be_scored_into_headline() -> None:
    with pytest.raises(ColdStartError, match="never scored into the headline"):
        CaseServingRecord("case-0", ServingState.COLD, 0.3, True)
    with pytest.raises(ColdStartError, match="never scored into the headline"):
        CaseServingRecord("case-0", ServingState.WARM, 0.9, False)


def test_recorded_run_round_trips_and_tampering_fails() -> None:
    judge = DegradingJudge()
    boundaries = iter([False, True])

    def keep_alive() -> bool:
        alive = next(boundaries)
        if not alive:
            judge.restart()
        return alive

    run = run_cold_start_controlled(
        _cases(6),
        judge.grade,
        ColdStartPolicy(warmup_probes=3, batch_size=3),
        keep_alive=keep_alive,
    )
    recorded = json.dumps(run.to_dict())
    assert run_from_json(recorded) == run

    def tampered(mutate) -> str:  # type: ignore[no-untyped-def]
        data = json.loads(recorded)
        mutate(data)
        return json.dumps(data)

    # Quarantined-but-scored laundering at the recorded boundary.
    with pytest.raises(ColdStartError):
        run_from_json(
            tampered(
                lambda d: d["records"][0].update(
                    serving_state="cold", cold_contaminated=True
                )
            )
        )
    # Headline mean that quietly includes cold scores.
    with pytest.raises(ColdStartError, match="headline_mean"):
        run_from_json(tampered(lambda d: d.update(headline_mean=0.5)))
    # Counts that disagree with the records.
    with pytest.raises(ColdStartError, match="quarantine_count"):
        run_from_json(tampered(lambda d: d.update(quarantine_count=2)))
    # Probes sent that the declaration cannot account for.
    with pytest.raises(ColdStartError, match="warmup_probes_sent"):
        run_from_json(tampered(lambda d: d.update(warmup_probes_sent=3)))
    # A boolean is not an integer at the boundary.
    with pytest.raises(ColdStartError, match="must be an integer"):
        run_from_json(tampered(lambda d: d.update(quarantine_count=True)))
    # Extra keys are refused, not ignored.
    with pytest.raises(ColdStartError, match="exactly"):
        run_from_json(tampered(lambda d: d.update(extra=1)))


def test_manifest_validation_recomputes_from_records() -> None:
    records = (
        CaseServingRecord("case-0", ServingState.WARM, 0.9, True),
        CaseServingRecord("case-1", ServingState.COLD, 0.3, False),
    )
    # Reachable sequence: warm initial, zero declared warmup, a
    # restart after case-0 leaves case-1 cold with no re-warmup.
    manifest = ColdStartManifest(
        initial_state=ServingState.WARM,
        declared_warmup_probes=0,
        warmup_probes_sent=0,
        quarantine_count=1,
        scored_count=1,
        restart_events=(RestartEvent(1, RestartReason.KEEP_ALIVE_FAILED),),
        headline_mean=0.9,
        cold_stratum_mean=0.3,
    )
    validate_manifest(records, manifest)
    blended = ColdStartManifest(
        initial_state=ServingState.WARM,
        declared_warmup_probes=0,
        warmup_probes_sent=0,
        quarantine_count=1,
        scored_count=1,
        restart_events=(RestartEvent(1, RestartReason.KEEP_ALIVE_FAILED),),
        headline_mean=0.6,
        cold_stratum_mean=0.3,
    )
    with pytest.raises(ColdStartError, match="headline_mean"):
        validate_manifest(records, blended)


def test_policy_and_monitoring_boundaries() -> None:
    with pytest.raises(ColdStartError, match="warmup_probes"):
        ColdStartPolicy(warmup_probes=-1)
    with pytest.raises(ColdStartError, match="warmup_probes"):
        ColdStartPolicy(warmup_probes=True)
    with pytest.raises(ColdStartError, match="batch_size"):
        run_cold_start_controlled(
            _cases(2),
            DegradingJudge().grade,
            ColdStartPolicy(warmup_probes=1),
            keep_alive=lambda: True,
        )
    with pytest.raises(ColdStartError, match="no cases"):
        run_cold_start_controlled([], DegradingJudge().grade, ColdStartPolicy(1))
    with pytest.raises(ColdStartError, match="duplicate"):
        run_cold_start_controlled(
            [GradedCase("case-0", "a"), GradedCase("case-0", "b")],
            DegradingJudge().grade,
            ColdStartPolicy(1),
        )


def test_warmup_failure_never_opens_scoring() -> None:
    graded: list[str] = []

    def grade(prompt: str) -> float:
        graded.append(prompt)
        raise RuntimeError("endpoint down")

    with pytest.raises(ColdStartError, match="scoring never opens"):
        run_cold_start_controlled(_cases(2), grade, ColdStartPolicy(warmup_probes=2))
    assert graded == ["warmup probe"]


def test_restart_event_invariants() -> None:
    with pytest.raises(ColdStartError, match="identical identities"):
        RestartEvent(
            3, RestartReason.TRANSPORT_IDENTITY_CHANGED, "pod-a", "pod-a"
        )
    with pytest.raises(ColdStartError, match="no transport identities"):
        RestartEvent(3, RestartReason.KEEP_ALIVE_FAILED, "pod-a", "pod-b")


@settings(max_examples=60, deadline=None)
@given(
    warmup=st.integers(min_value=0, max_value=6),
    n_cases=st.integers(min_value=1, max_value=24),
    batch=st.integers(min_value=1, max_value=8),
    restarts=st.lists(st.booleans(), min_size=24, max_size=24),
)
def test_headline_never_contains_a_cold_grading(
    warmup: int, n_cases: int, batch: int, restarts: list[bool]
) -> None:
    """Property: whatever the restart pattern, every headline
    record was graded warm and the manifest recomputes."""
    judge = DegradingJudge()
    boundary_index = iter(range(len(restarts)))

    def keep_alive() -> bool:
        alive = restarts[next(boundary_index)]
        if not alive:
            judge.restart()
        return alive

    run = run_cold_start_controlled(
        _cases(n_cases),
        judge.grade,
        ColdStartPolicy(warmup_probes=warmup, batch_size=batch),
        keep_alive=keep_alive,
    )
    warm_scores = [r.score for r in run.records if not r.cold_contaminated]
    if warm_scores:
        assert run.headline_mean == pytest.approx(
            sum(warm_scores) / len(warm_scores)
        )
        assert all(r.scored_in_headline for r in run.records if not r.cold_contaminated)
    else:
        assert run.headline_mean is None
    assert run.manifest.quarantine_count + run.manifest.scored_count == n_cases
    # The recorded form always revalidates.
    assert run_from_json(json.dumps(run.to_dict())) == run


def _suite() -> EvalSuite:
    return EvalSuite(
        name="cold-start-suite",
        cases=[
            EvalCase(
                id=f"case-{i}",
                input=f"prompt {i}",
                expected=ExpectedOutput(contains=["ok"]),
            )
            for i in range(6)
        ],
    )


def test_engine_run_warmup_probes_absorb_cold_gradings() -> None:
    calls: list[str] = []

    def agent(prompt: str) -> str:
        calls.append(prompt)
        # First 3 calls after start are cold-served garbage.
        return "garbage" if len(calls) <= COLD_GRADINGS else "ok"

    result = EvalRunner().run(
        _suite(), agent, cold_start_policy=ColdStartPolicy(warmup_probes=3)
    )
    assert result.pass_rate == 1.0
    assert result.passed == 6
    assert result.cold_start_manifest is not None
    assert result.cold_start_manifest.warmup_probes_sent == 3
    assert result.cold_start_manifest.quarantine_count == 0
    assert all(r.details["serving_state"] == "warm" for r in result.results)
    # Probes are not per-case results.
    assert [r.case_id for r in result.results] == [f"case-{i}" for i in range(6)]


def test_engine_run_quarantines_cold_cases_from_pass_rate() -> None:
    def agent(prompt: str) -> str:
        return "ok"

    result = EvalRunner().run(
        _suite(), agent, cold_start_policy=ColdStartPolicy(warmup_probes=0)
    )
    # Every case graded cold: none scored, pass rate over an empty
    # headline, manifest says so instead of hiding it.
    assert result.passed == 0
    assert result.failed == 0
    assert result.cold_start_manifest is not None
    assert result.cold_start_manifest.quarantine_count == 6
    assert result.cold_start_manifest.headline_mean is None
    assert all(r.details["cold_contaminated"] for r in result.results)


def test_engine_run_without_policy_is_unchanged() -> None:
    result = EvalRunner().run(_suite(), lambda prompt: "ok")
    assert result.pass_rate == 1.0
    assert result.cold_start_manifest is None
    assert "serving_state" not in result.results[0].details
    with pytest.raises(ColdStartError, match="cold_start_policy"):
        EvalRunner().run(_suite(), lambda prompt: "ok", keep_alive=lambda: True)


def test_manifest_reachability_refuses_cherry_picked_quarantine() -> None:
    # Flip a warm record to cold and update every derived number:
    # arithmetic invariants hold, reachability must still refuse.
    records = (
        CaseServingRecord("case-0", ServingState.WARM, 0.9, True),
        CaseServingRecord("case-1", ServingState.COLD, 0.3, False),
        CaseServingRecord("case-2", ServingState.WARM, 0.9, True),
    )
    manifest = ColdStartManifest(
        initial_state=ServingState.COLD,
        declared_warmup_probes=3,
        warmup_probes_sent=3,
        quarantine_count=1,
        scored_count=2,
        restart_events=(),
        headline_mean=0.9,
        cold_stratum_mean=0.3,
    )
    with pytest.raises(ColdStartError, match="not reachable"):
        validate_manifest(records, manifest)


def test_engine_all_quarantined_pass_rate_is_none_not_zero() -> None:
    suite = EvalSuite(
        name="cold",
        cases=[
            EvalCase(id=f"case-{i}", input="x", expected=ExpectedOutput(contains=["x"]))
            for i in range(3)
        ],
    )
    result = EvalRunner().run(
        suite, lambda prompt: "x", cold_start_policy=ColdStartPolicy(warmup_probes=0)
    )
    assert result.pass_rate is None
    assert result.cold_start_manifest is not None
    assert result.cold_start_manifest.headline_mean is None
    assert "n/a" in result.summary()


def test_engine_reserved_probe_id_refused_before_grading() -> None:
    suite = EvalSuite(
        name="cold",
        cases=[
            EvalCase(
                id="warmup-probe-1", input="x", expected=ExpectedOutput(contains=["x"])
            )
        ],
    )
    calls: list[str] = []

    def agent(prompt: str) -> str:
        calls.append(prompt)
        return "x"

    with pytest.raises(ColdStartError, match="reserved"):
        EvalRunner().run(
            suite, agent, cold_start_policy=ColdStartPolicy(warmup_probes=1)
        )
    assert calls == []
