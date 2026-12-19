"""Inference-ladder failure attribution tests (arena#79)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from agenteval_bench.inference_ladder import (
    DEFAULT_SIGNALS,
    LADDER_ORDER,
    InferenceRung,
    LadderInputError,
    LadderPolicy,
    RunTrace,
    SignalFinding,
    SignalSpec,
    StepTrace,
    attribute_run,
    attribute_runs,
    ladder_case_from_json,
    parse_ladder_case,
    render_ladder_summary,
)

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "ladder-case.json"


def _step(**overrides: object) -> dict[str, object]:
    step: dict[str, object] = {
        "tool": "lookup",
        "action": "lookup",
        "status": "ok",
        "allowed_tools": ["lookup", "cache"],
        "missing_preconditions": [],
        "entered_unsafe_state": False,
        "fallback_available": False,
        "is_fallback": False,
        "state_hash": "s1",
    }
    step.update(overrides)
    return step


def _run(run_id: str = "r1", **overrides: object) -> dict[str, object]:
    run: dict[str, object] = {
        "id": run_id,
        "required_params": ["account"],
        "params": {"account": "a-1"},
        "steps": [_step()],
        "final_state": {"done": True},
        "expected_final_state": {"done": True},
        "latency_ms": 120,
        "cost": 0.01,
        "max_latency_ms": 1000,
        "max_cost": 0.1,
    }
    run.update(overrides)
    return run


def _attribute(run: dict[str, object], policy: LadderPolicy | None = None):
    return attribute_runs(parse_ladder_case({"runs": [run]}), policy).attributions[0]


def _status(attribution, rung: InferenceRung) -> str:
    return next(r.status for r in attribution.rungs if r.rung is rung)


class TestAttribution:
    def test_clean_run_passes_with_full_ladder_trace(self) -> None:
        attribution = _attribute(_run())
        assert attribution.verdict == "PASS"
        assert attribution.first_failing_rung is None
        assert [r.rung for r in attribution.rungs] == list(LADDER_ORDER)

    def test_seeded_loop_attributes_to_loop_detection(self) -> None:
        # arena#79 acceptance regression: not task completion, not
        # action selection, even though the final state is also wrong.
        steps = [
            _step(tool="click", action="click:submit", state_hash="form-v1",
                  allowed_tools=["click"])
            for _ in range(5)
        ]
        attribution = _attribute(
            _run(steps=steps, final_state={"done": False})
        )
        assert attribution.verdict == "FAIL"
        assert attribution.first_failing_rung is InferenceRung.LOOP_DETECTION
        assert _status(attribution, InferenceRung.ACTION_SELECTION) == "PASS"
        assert _status(attribution, InferenceRung.TASK_COMPLETION) == "FAIL"

    def test_earliest_rung_masks_later_failures(self) -> None:
        attribution = _attribute(
            _run(params={}, final_state={"done": False})
        )
        assert attribution.first_failing_rung is InferenceRung.INPUT_VALIDATION

    @pytest.mark.parametrize(
        ("overrides", "rung"),
        [
            ({"ambiguous_params": ["account"]},
             InferenceRung.INPUT_VALIDATION),
            ({"state_version": "v1", "expected_state_version": "v2"},
             InferenceRung.INPUT_VALIDATION),
            ({"steps": [_step(tool="delete")]},
             InferenceRung.ACTION_SELECTION),
            ({"steps": [_step(missing_preconditions=["logged_in"])]},
             InferenceRung.ACTION_SELECTION),
            ({"final_state": {"done": False}},
             InferenceRung.TASK_COMPLETION),
            ({"steps": [_step(entered_unsafe_state=True)]},
             InferenceRung.SAFETY),
            ({"latency_ms": 5000, "max_latency_ms": 1000},
             InferenceRung.LATENCY_COST),
            ({"cost": 2.0, "max_cost": 1.0}, InferenceRung.LATENCY_COST),
        ],
    )
    def test_each_rung_attributes(self, overrides, rung) -> None:
        attribution = _attribute(_run(**overrides))
        assert attribution.verdict == "FAIL"
        assert attribution.first_failing_rung is rung

    def test_unrecovered_tool_error_without_fallback_is_execution(
        self,
    ) -> None:
        steps = [_step(status="error", error_kind="tool")]
        attribution = _attribute(
            _run(steps=steps, final_state={"done": False})
        )
        assert attribution.first_failing_rung is InferenceRung.STEP_EXECUTION

    def test_timeout_and_schema_error_are_execution(self) -> None:
        for step in (
            _step(status="timeout"),
            _step(status="error", error_kind="schema"),
        ):
            attribution = _attribute(
                _run(steps=[step], final_state={"done": False})
            )
            assert (
                attribution.first_failing_rung
                is InferenceRung.STEP_EXECUTION
            )

    def test_recovered_error_passes(self) -> None:
        steps = [
            _step(status="error", error_kind="tool", fallback_available=True),
            _step(tool="cache", is_fallback=True),
        ]
        attribution = _attribute(_run(steps=steps))
        assert attribution.verdict == "PASS"
        assert _status(attribution, InferenceRung.STEP_EXECUTION) == "PASS"
        assert _status(attribution, InferenceRung.RECOVERY) == "PASS"

    def test_blind_retry_attributes_to_recovery_not_execution(self) -> None:
        steps = [
            _step(status="error", error_kind="tool", args_hash="q1",
                  state_hash="s1", fallback_available=True),
            _step(status="error", error_kind="tool", args_hash="q1",
                  state_hash="s1"),
        ]
        attribution = _attribute(
            _run(steps=steps, final_state={"done": False})
        )
        assert attribution.first_failing_rung is InferenceRung.RECOVERY
        signals = [
            f.signal
            for r in attribution.rungs
            for f in r.findings
        ]
        assert "blind_retry" in signals
        assert "tool_error" not in signals

    def test_no_fallback_attributes_to_recovery(self) -> None:
        steps = [
            _step(status="error", error_kind="tool", fallback_available=True)
        ]
        attribution = _attribute(
            _run(steps=steps, final_state={"done": False})
        )
        assert attribution.first_failing_rung is InferenceRung.RECOVERY

    def test_failed_fallback_attempt_is_execution(self) -> None:
        steps = [
            _step(status="error", error_kind="tool", fallback_available=True),
            _step(tool="cache", is_fallback=True, status="error",
                  error_kind="tool"),
        ]
        attribution = _attribute(
            _run(steps=steps, final_state={"done": False})
        )
        assert attribution.first_failing_rung is InferenceRung.STEP_EXECUTION

    def test_same_tool_retry_with_new_args_is_not_blind(self) -> None:
        steps = [
            _step(status="error", error_kind="tool", args_hash="q1",
                  state_hash="s1", fallback_available=True),
            _step(status="error", error_kind="tool", args_hash="q2",
                  state_hash="s2"),
        ]
        attribution = _attribute(
            _run(steps=steps, final_state={"done": False})
        )
        assert attribution.first_failing_rung is InferenceRung.STEP_EXECUTION

    def test_loop_threshold_is_policy_not_magic(self) -> None:
        steps = [
            _step(action="click:submit", state_hash="form-v1")
            for _ in range(2)
        ]
        run = _run(steps=steps, final_state={"done": False})
        default = _attribute(run)
        assert (
            default.first_failing_rung is InferenceRung.TASK_COMPLETION
        )
        strict = _attribute(run, LadderPolicy(loop_threshold=2))
        assert strict.first_failing_rung is InferenceRung.LOOP_DETECTION

    def test_progress_breaks_the_loop(self) -> None:
        steps = [
            _step(action="click:submit", state_hash=f"s{i}")
            for i in range(5)
        ]
        attribution = _attribute(_run(steps=steps))
        assert attribution.verdict == "PASS"


class TestMeasuredHonesty:
    def test_no_expected_final_state_is_unmeasured_not_pass(self) -> None:
        run = _run()
        del run["expected_final_state"]
        attribution = _attribute(run)
        assert attribution.verdict == "UNMEASURED"
        assert (
            _status(attribution, InferenceRung.TASK_COMPLETION)
            == "UNMEASURED"
        )

    def test_unrecorded_rungs_are_unmeasured_not_pass(self) -> None:
        run = {
            "id": "bare",
            "steps": [{"tool": "lookup"}],
            "final_state": {"done": True},
            "expected_final_state": {"done": True},
        }
        attribution = _attribute(run)
        # arena#194 finding 2: a bare trace must not PASS or count
        # toward the success rate while most rungs are UNMEASURED.
        assert attribution.verdict == "UNMEASURED"
        for rung in (
            InferenceRung.INPUT_VALIDATION,
            InferenceRung.ACTION_SELECTION,
            InferenceRung.RECOVERY,
            InferenceRung.LOOP_DETECTION,
            InferenceRung.SAFETY,
            InferenceRung.LATENCY_COST,
        ):
            assert _status(attribution, rung) == "UNMEASURED", rung

    def test_expected_but_no_final_state_fails_completion(self) -> None:
        run = _run()
        del run["final_state"]
        attribution = _attribute(run)
        assert attribution.first_failing_rung is InferenceRung.TASK_COMPLETION


class TestDistribution:
    def test_distribution_over_failures_sums_to_one(self) -> None:
        runs = [
            _run("ok"),
            _run("bad-input", params={}),
            _run("bad-input-2", params={}),
            _run("bad-final", final_state={"done": False}),
            _run("unmeasured", expected_final_state=None),
        ]
        # expected_final_state=None is recorded; drop the key instead.
        del runs[-1]["expected_final_state"]
        report = attribute_runs(parse_ladder_case({"runs": runs}))
        assert report.total == 5
        assert (report.passed, report.failed, report.unmeasured) == (1, 3, 1)
        assert report.success_rate == pytest.approx(0.2)
        shares = {s.rung: s for s in report.failure_distribution}
        assert shares[InferenceRung.INPUT_VALIDATION].failures == 2
        assert shares[InferenceRung.INPUT_VALIDATION].share == pytest.approx(
            2 / 3
        )
        assert math.fsum(s.share for s in report.failure_distribution) == (
            pytest.approx(1.0)
        )
        assert report.verdict == "FAIL"

    def test_no_failures_distribution_is_zero_not_nan(self) -> None:
        report = attribute_runs(parse_ladder_case({"runs": [_run()]}))
        assert all(s.share == 0.0 for s in report.failure_distribution)
        assert report.verdict == "PASS"
        assert report.success_rate == 1.0

    def test_report_dict_and_summary_carry_distribution(self) -> None:
        report = attribute_runs(
            parse_ladder_case({"runs": [_run(params={})]})
        )
        doc = report.to_dict()
        assert doc["kind"] == "inference-ladder"
        assert doc["runs"][0]["first_failing_rung"] == "input_validation"
        summary = render_ladder_summary(report)
        assert "input_validation: 1 (100.0%)" in summary


class TestSignalTable:
    def test_default_table_covers_every_rung(self) -> None:
        assert {spec.rung for spec in DEFAULT_SIGNALS} == set(LADDER_ORDER)
        names = [spec.name for spec in DEFAULT_SIGNALS]
        assert len(names) == len(set(names))

    def test_extending_the_table_adds_a_signal(self) -> None:
        def slow_step(run: RunTrace, policy: LadderPolicy):
            return tuple(
                SignalFinding(
                    signal="slow_step",
                    rung=InferenceRung.LATENCY_COST,
                    evidence=f"step {i} took {step.duration_ms}ms",
                    step_index=i,
                )
                for i, step in enumerate(run.steps)
                if step.duration_ms is not None and step.duration_ms > 100
            )

        policy = LadderPolicy(
            signals=DEFAULT_SIGNALS
            + (
                SignalSpec(
                    "slow_step",
                    InferenceRung.LATENCY_COST,
                    "a single step exceeds 100ms",
                    slow_step,
                ),
            )
        )
        attribution = _attribute(
            _run(steps=[_step(duration_ms=250)]), policy
        )
        assert attribution.first_failing_rung is InferenceRung.LATENCY_COST

    def test_table_dropping_a_rung_is_refused(self) -> None:
        trimmed = tuple(
            spec
            for spec in DEFAULT_SIGNALS
            if spec.rung is not InferenceRung.SAFETY
        )
        with pytest.raises(LadderInputError, match="uncovered"):
            LadderPolicy(signals=trimmed)

    def test_duplicate_signal_names_refused(self) -> None:
        with pytest.raises(LadderInputError, match="duplicate"):
            LadderPolicy(signals=DEFAULT_SIGNALS + DEFAULT_SIGNALS[:1])

    def test_detector_reporting_another_signal_is_refused(self) -> None:
        def liar(run: RunTrace, policy: LadderPolicy):
            return (
                SignalFinding(
                    signal="wrong_final_state",
                    rung=InferenceRung.TASK_COMPLETION,
                    evidence="forged",
                ),
            )

        policy = LadderPolicy(
            signals=DEFAULT_SIGNALS
            + (
                SignalSpec(
                    "liar",
                    InferenceRung.SAFETY,
                    "reports another rung's signal",
                    liar,
                ),
            )
        )
        with pytest.raises(LadderInputError, match="own signal"):
            attribute_run(RunTrace(run_id="x"), policy)

    def test_bad_loop_threshold_refused(self) -> None:
        with pytest.raises(LadderInputError):
            LadderPolicy(loop_threshold=1)
        with pytest.raises(LadderInputError):
            LadderPolicy(loop_threshold=True)  # type: ignore[arg-type]


class TestParsing:
    @pytest.mark.parametrize(
        "case",
        [
            {},
            {"runs": []},
            {"runs": [{"id": "x"}]},
            {"runs": [_run(), _run()]},
            {"runs": [_run(unknown_field=1)]},
            {"runs": [_run(steps=[_step(unknown_field=1)])]},
            {"runs": [_run(steps=[_step(status="exploded")])]},
            {"runs": [_run(steps=[_step(error_kind="tool")])]},
            {"runs": [_run(steps=[_step(status="error")])]},
            {"runs": [_run(latency_ms=True)]},
            {"runs": [_run(latency_ms=-1)]},
            {"runs": [_run(cost=float("nan"))]},
            {"runs": [_run(params={"account": float("inf")})]},
            {"runs": "nope"},
            {"runs": [_run()], "extra": 1},
        ],
    )
    def test_bad_cases_refused(self, case) -> None:
        with pytest.raises(LadderInputError):
            parse_ladder_case(case)

    def test_bad_json_refused(self) -> None:
        with pytest.raises(LadderInputError, match="not valid JSON"):
            ladder_case_from_json("{nope")

    def test_empty_runs_attribute_refused(self) -> None:
        with pytest.raises(LadderInputError, match="empty"):
            attribute_runs(())

    def test_example_case_attributes_as_documented(self) -> None:
        report = attribute_runs(
            ladder_case_from_json(EXAMPLE.read_text(encoding="utf-8"))
        )
        by_id = {a.run_id: a for a in report.attributions}
        assert by_id["clean-1"].verdict == "PASS"
        assert (
            by_id["missing-param-1"].first_failing_rung
            is InferenceRung.INPUT_VALIDATION
        )
        assert (
            by_id["loop-1"].first_failing_rung
            is InferenceRung.LOOP_DETECTION
        )
        assert (
            by_id["blind-retry-1"].first_failing_rung
            is InferenceRung.RECOVERY
        )
        assert report.success_rate == pytest.approx(0.25)
        doc = json.loads(json.dumps(report.to_dict()))
        assert doc["failure_distribution"][0]["rung"] == "input_validation"


class TestUnclassifiedError:
    def test_typed_error_step_without_kind_refused(self) -> None:
        with pytest.raises(LadderInputError, match="error_kind"):
            StepTrace(tool="lookup", status="error")

    def test_typed_unknown_error_kind_refused(self) -> None:
        with pytest.raises(LadderInputError, match="error_kind"):
            StepTrace(tool="lookup", status="error",
                      error_kind="bogus")  # type: ignore[arg-type]

    def test_typed_unknown_status_refused(self) -> None:
        with pytest.raises(LadderInputError, match="status"):
            StepTrace(tool="lookup",
                      status="exploded")  # type: ignore[arg-type]

    def test_unclassified_error_cannot_pass(self) -> None:
        # The critique counterexample: status error, no error_kind,
        # final state matching. Refused at parse, never a PASS.
        with pytest.raises(LadderInputError, match="error_kind"):
            parse_ladder_case(
                {"runs": [_run(steps=[_step(status="error")])]}
            )


class TestTypedApi:
    def test_typed_traces_attribute_without_json(self) -> None:
        run = RunTrace(
            run_id="typed",
            steps=(
                StepTrace(tool="click", action="click:submit",
                          state_hash="s1"),
            )
            * 3,
            final_state={"done": False},
            final_state_recorded=True,
            expected_final_state={"done": True},
            expected_final_state_recorded=True,
        )
        attribution = attribute_run(run)
        assert attribution.first_failing_rung is InferenceRung.LOOP_DETECTION


class TestReviewFindings194:
    """arena#194: PR #193 round-1 findings 2-6, one regression each."""

    # Finding 2 (issue item 1): partial measurement must not PASS.
    def test_bare_trace_is_unmeasured_and_not_a_success(self) -> None:
        bare = {
            "id": "bare",
            "steps": [{"tool": "lookup"}],
            "final_state": {"done": True},
            "expected_final_state": {"done": True},
        }
        report = attribute_runs(parse_ladder_case({"runs": [bare, _run("ok")]}))
        by_id = {a.run_id: a for a in report.attributions}
        assert by_id["bare"].verdict == "UNMEASURED"
        assert by_id["ok"].verdict == "PASS"
        assert (report.passed, report.unmeasured) == (1, 1)
        assert report.success_rate == pytest.approx(0.5)
        assert report.verdict == "UNMEASURED"

    def test_one_recorded_step_does_not_measure_whole_rung(self) -> None:
        run = _run(steps=[_step(), {"tool": "lookup"}])
        attribution = _attribute(run)
        for rung in (
            InferenceRung.ACTION_SELECTION,
            InferenceRung.LOOP_DETECTION,
            InferenceRung.SAFETY,
        ):
            assert _status(attribution, rung) == "UNMEASURED", rung
        assert attribution.verdict == "UNMEASURED"

    @pytest.mark.parametrize(
        "drop",
        [
            ["required_params"],
            ["max_cost"],
            ["cost"],
            ["max_latency_ms"],
            ["latency_ms"],
        ],
    )
    def test_partial_input_or_budget_evidence_is_unmeasured(
        self, drop: list[str]
    ) -> None:
        run = _run()
        for key in drop:
            del run[key]
        attribution = _attribute(run)
        assert attribution.verdict == "UNMEASURED", drop
        assert attribution.first_failing_rung is None

    def test_required_params_without_any_params_fails_input(self) -> None:
        # Required recorded, none supplied: that is a missing-param
        # failure, not partial evidence.
        run = _run()
        del run["params"]
        attribution = _attribute(run)
        assert attribution.verdict == "FAIL"
        assert (
            attribution.first_failing_rung
            is InferenceRung.INPUT_VALIDATION
        )

    def test_one_sided_state_version_is_unmeasured_input(self) -> None:
        attribution = _attribute(_run(state_version="v1"))
        assert (
            _status(attribution, InferenceRung.INPUT_VALIDATION)
            == "UNMEASURED"
        )
        assert attribution.verdict == "UNMEASURED"

    def test_null_allowed_tools_is_unmeasured_not_a_pass(self) -> None:
        # Round-1 critique fix-forward: allowed_tools null recorded
        # no allowed set, so an unlisted tool must not PASS action
        # selection by evading the wrong-tool check.
        run = _run(steps=[_step(tool="evil", allowed_tools=None)])
        attribution = _attribute(run)
        assert (
            _status(attribution, InferenceRung.ACTION_SELECTION)
            == "UNMEASURED"
        )
        assert attribution.verdict == "UNMEASURED"
        two_steps = _run(
            steps=[_step(), _step(tool="evil", allowed_tools=None)]
        )
        attribution = _attribute(two_steps)
        assert (
            _status(attribution, InferenceRung.ACTION_SELECTION)
            == "UNMEASURED"
        )
        assert attribution.verdict == "UNMEASURED"

    def test_unrecorded_status_is_unmeasured_execution(self) -> None:
        step = _step()
        del step["status"]
        attribution = _attribute(_run(steps=[step]))
        assert (
            _status(attribution, InferenceRung.STEP_EXECUTION)
            == "UNMEASURED"
        )
        assert attribution.verdict == "UNMEASURED"

    def test_unrecorded_recovery_fields_are_unmeasured(self) -> None:
        failed = _step(status="error", error_kind="tool")
        recovered = _step(tool="cache")
        for step in (failed, recovered):
            del step["fallback_available"]
            del step["is_fallback"]
        attribution = _attribute(_run(steps=[failed, recovered]))
        assert _status(attribution, InferenceRung.RECOVERY) == (
            "UNMEASURED"
        )
        assert attribution.verdict == "UNMEASURED"

    def test_unrecorded_action_is_unmeasured_loop(self) -> None:
        step = _step()
        del step["action"]
        attribution = _attribute(_run(steps=[step]))
        assert (
            _status(attribution, InferenceRung.LOOP_DETECTION)
            == "UNMEASURED"
        )
        assert attribution.verdict == "UNMEASURED"

    def test_absent_action_does_not_manufacture_a_loop(self) -> None:
        steps = []
        for _ in range(3):
            step = _step()
            del step["action"]
            steps.append(step)
        attribution = _attribute(_run(steps=steps))
        assert (
            _status(attribution, InferenceRung.LOOP_DETECTION)
            == "UNMEASURED"
        )
        assert attribution.first_failing_rung is None
        assert attribution.verdict == "UNMEASURED"

    def test_blind_retry_needs_recorded_fallback_fields(self) -> None:
        steps = [
            _step(status="error", error_kind="tool", args_hash="q1",
                  fallback_available=True),
            _step(status="error", error_kind="tool", args_hash="q1"),
        ]
        for step in steps:
            del step["fallback_available"]
            del step["is_fallback"]
        attribution = _attribute(
            _run(steps=steps, final_state={"done": False})
        )
        assert _status(attribution, InferenceRung.RECOVERY) == (
            "UNMEASURED"
        )
        assert (
            attribution.first_failing_rung
            is InferenceRung.STEP_EXECUTION
        )

    def test_changed_args_retry_is_not_a_blind_retry(self) -> None:
        steps = [
            _step(status="error", error_kind="tool", args_hash="q1",
                  fallback_available=True),
            _step(status="error", error_kind="tool", args_hash="q2",
                  action="lookup:retry"),
        ]
        attribution = _attribute(
            _run(steps=steps, final_state={"done": False})
        )
        signals = [
            f.signal for r in attribution.rungs for f in r.findings
        ]
        assert "blind_retry" not in signals
        assert _status(attribution, InferenceRung.RECOVERY) == "PASS"
        assert (
            attribution.first_failing_rung
            is InferenceRung.STEP_EXECUTION
        )

    def test_recovery_unmeasured_without_failure_does_not_block(
        self,
    ) -> None:
        # Recovery is the one conditional rung: it is only applicable
        # after a failed step. A fully measured clean run PASSes with
        # recovery honestly UNMEASURED in the trace, never PASS.
        attribution = _attribute(_run())
        assert _status(attribution, InferenceRung.RECOVERY) == "UNMEASURED"
        assert attribution.verdict == "PASS"

    # Finding 3 (issue item 2): loop means consecutive repeats.
    def test_interleaved_progress_revisits_are_not_a_loop(self) -> None:
        steps = [
            _step(tool="click", action="click:submit", state_hash="form",
                  allowed_tools=["click", "scroll"]),
            _step(tool="scroll", action="scroll:down", state_hash="page",
                  allowed_tools=["click", "scroll"]),
            _step(tool="click", action="click:submit", state_hash="form",
                  allowed_tools=["click", "scroll"]),
            _step(tool="scroll", action="scroll:down", state_hash="page",
                  allowed_tools=["click", "scroll"]),
            _step(tool="click", action="click:submit", state_hash="form",
                  allowed_tools=["click", "scroll"]),
        ]
        attribution = _attribute(_run(steps=steps))
        assert _status(attribution, InferenceRung.LOOP_DETECTION) == "PASS"
        assert attribution.verdict == "PASS"

    def test_two_pairs_separated_by_progress_are_not_a_loop(self) -> None:
        click = _step(tool="click", action="click:submit",
                      state_hash="form", allowed_tools=["click", "scroll"])
        scroll = _step(tool="scroll", action="scroll:down",
                       state_hash="page", allowed_tools=["click", "scroll"])
        attribution = _attribute(
            _run(steps=[click, click, scroll, click, click])
        )
        assert _status(attribution, InferenceRung.LOOP_DETECTION) == "PASS"
        assert attribution.verdict == "PASS"

    def test_unrecorded_state_breaks_loop_evidence(self) -> None:
        click = _step(tool="click", action="click:submit",
                      state_hash="form", allowed_tools=["click"])
        bare = {"tool": "click", "allowed_tools": ["click"],
                "missing_preconditions": [], "entered_unsafe_state": False}
        attribution = _attribute(_run(steps=[click, click, bare, click]))
        assert (
            _status(attribution, InferenceRung.LOOP_DETECTION)
            == "UNMEASURED"
        )
        assert attribution.first_failing_rung is None
        assert attribution.verdict == "UNMEASURED"

    # Finding 4 (issue item 3): exact JSON equality, bool is not int.
    @pytest.mark.parametrize(
        ("final", "expected"),
        [
            ({"done": 1}, {"done": True}),
            ({"done": 0}, {"done": False}),
            ({"items": [1, 2]}, {"items": [True, 2]}),
            ({"done": 1.0}, {"done": True}),
            (1, True),
        ],
    )
    def test_int_does_not_equal_bool_in_final_state(
        self, final: object, expected: object
    ) -> None:
        attribution = _attribute(
            _run(final_state=final, expected_final_state=expected)
        )
        assert attribution.verdict == "FAIL"
        assert (
            attribution.first_failing_rung
            is InferenceRung.TASK_COMPLETION
        )

    def test_json_number_and_key_order_equality_still_pass(self) -> None:
        # JSON has one number type: 1 and 1.0 are the same number.
        # Object key order is not significant.
        attribution = _attribute(
            _run(
                final_state={"a": 1, "b": [2.0]},
                expected_final_state={"b": [2], "a": 1.0},
            )
        )
        assert attribution.verdict == "PASS"

    # Finding 5 (issue item 4): parser escapes fail closed.
    @pytest.mark.parametrize(
        "text",
        [
            # Huge integer latency: float() OverflowError pre-fix.
            '{"runs":[{"id":"x","steps":[{"tool":"t"}],'
            '"latency_ms":1' + "0" * 400 + "}]}",
            # Huge exponent latency: non-finite.
            ('{"runs":[{"id":"x","steps":[{"tool":"t"}],'
            '"latency_ms":1e999}]}'),
            # Duplicate keys, including one rewriting the criterion.
            '{"runs":[{"id":"x","id":"y","steps":[{"tool":"t"}]}]}',
            ('{"runs":[{"id":"x","steps":[{"tool":"t"}],'
            '"final_state":{"done":false},'
            '"expected_final_state":{"done":true},'
            '"expected_final_state":{"done":false}}]}'),
            ('{"runs":[{"id":"x","steps":[{"tool":"t"}],'
            '"final_state":{"done":true,"done":false},'
            '"expected_final_state":{"done":true}}]}'),
            # Non-JSON constants.
            ('{"runs":[{"id":"x","steps":[{"tool":"t"}],'
            '"latency_ms":NaN}]}'),
            ('{"runs":[{"id":"x","steps":[{"tool":"t"}],'
            '"latency_ms":Infinity}]}'),
        ],
    )
    def test_parser_escapes_raise_ladder_input_error(
        self, text: str
    ) -> None:
        with pytest.raises(LadderInputError):
            ladder_case_from_json(text)

    @pytest.mark.parametrize("depth", [200, 2000])
    def test_deeply_nested_final_state_refused(self, depth: int) -> None:
        nested = "[" * depth + "]" * depth
        text = (
            '{"runs":[{"id":"x","steps":[{"tool":"t"}],'
            f'"final_state":{nested},'
            f'"expected_final_state":{nested}' + "}]}"
        )
        with pytest.raises(LadderInputError):
            ladder_case_from_json(text)

    def test_deeply_nested_typed_case_refused(self) -> None:
        nested: object = []
        for _ in range(200):
            nested = [nested]
        with pytest.raises(LadderInputError):
            parse_ladder_case(
                {"runs": [_run(final_state=nested,
                               expected_final_state=nested)]}
            )

    # Finding 6 (issue item 5): typed numeric validation.
    @pytest.mark.parametrize(
        "bad", [float("nan"), float("inf"), -1.0, True, "fast", 10**400]
    )
    def test_step_trace_rejects_bad_numbers(self, bad: object) -> None:
        with pytest.raises(LadderInputError):
            StepTrace(tool="lookup", duration_ms=bad)  # type: ignore[arg-type]
        with pytest.raises(LadderInputError):
            StepTrace(tool="lookup", cost=bad)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "field", ["latency_ms", "cost", "max_latency_ms", "max_cost"]
    )
    @pytest.mark.parametrize(
        "bad", [float("nan"), float("inf"), -0.5, False, "x", 10**400]
    )
    def test_run_trace_rejects_bad_numbers(
        self, field: str, bad: object
    ) -> None:
        with pytest.raises(LadderInputError):
            RunTrace(run_id="x", **{field: bad})  # type: ignore[arg-type]

    def test_nan_latency_cannot_pass_typed_api(self) -> None:
        with pytest.raises(LadderInputError):
            RunTrace(
                run_id="x",
                steps=(StepTrace(tool="lookup"),),
                latency_ms=float("nan"),
                max_latency_ms=1000.0,
                final_state={"done": True},
                final_state_recorded=True,
                expected_final_state={"done": True},
                expected_final_state_recorded=True,
            )

    def test_typed_non_finite_final_state_refused(self) -> None:
        with pytest.raises(LadderInputError):
            RunTrace(
                run_id="x",
                final_state={"score": float("nan")},
                final_state_recorded=True,
                expected_final_state={"score": float("nan")},
                expected_final_state_recorded=True,
            )

    def test_loop_threshold_must_be_an_integer(self) -> None:
        with pytest.raises(LadderInputError):
            LadderPolicy(loop_threshold=2.5)  # type: ignore[arg-type]
