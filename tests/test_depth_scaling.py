"""Depth-scaling tests (arena#61): breakpoint, slope, gate, refusals.

Adversarial core: a candidate with higher mean accuracy but an
earlier breakpoint must fail the regression gate, a bare accuracy
number must be refused as a gate input, and a thin or missing level
must be refused rather than dropped (dropping the level where the
model breaks is how a flat number hides the collapse).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.cli import cmd_depth
from agenteval_bench.depth_scaling import (
    ComplexityAxes,
    ComplexityAxis,
    DepthObservation,
    DepthPolicy,
    DepthScalingError,
    SingleAccuracyError,
    analyze_depth,
    check_depth_regression,
    depth_observations_from_json,
    generate_chain_task,
    require_depth_report,
    score_chain_response,
    verify_depth_report,
)

LEVELS = (1, 2, 4, 8, 16)


def obs_for(validity_by_level: dict[int, float], per_level: int = 5,
            correct: bool = True) -> list[DepthObservation]:
    rows: list[DepthObservation] = []
    for level, validity in validity_by_level.items():
        for _ in range(per_level):
            rows.append(
                DepthObservation(
                    axes=ComplexityAxes(hops=level, constraints=0, steps=16, distractors=0),
                    correct=correct,
                    contradictions=0 if validity >= 0.9 else 1,
                    step_validity=validity,
                )
            )
    return rows


BASE = {1: 1.0, 2: 1.0, 4: 0.95, 8: 0.6, 16: 0.3}


def analyze(rows, axis=ComplexityAxis.HOPS, policy=None, model="m1",
            task_family="synthetic-chain"):
    return analyze_depth(
        rows, axis, model=model, task_family=task_family, policy=policy
    )


class TestBreakpoint:
    def test_breakpoint_and_measured_envelope(self) -> None:
        report = analyze(obs_for(BASE), ComplexityAxis.HOPS)
        assert report.breakpoint == 8
        assert report.envelope_up_to == 4
        assert report.degradation_slope < 0.0
        assert [c.level for c in report.levels] == list(LEVELS)
        # Three curves travel together, never accuracy alone.
        for curve in report.levels:
            assert 0.0 <= curve.accuracy <= 1.0
            assert 0.0 <= curve.contradiction_rate <= 1.0
            assert 0.0 <= curve.fitted_validity <= 1.0
        assert report.to_dict()["mean_accuracy_is_gate"] is False

    def test_never_collapses_envelope_only_to_largest_swept(self) -> None:
        report = analyze(obs_for({1: 1.0, 2: 0.99, 4: 0.95, 8: 0.92}))
        assert report.breakpoint is None
        assert report.envelope_up_to == 8
        assert "no claim beyond" in report.summary()

    def test_collapses_immediately_envelope_empty(self) -> None:
        report = analyze(obs_for({1: 0.5, 2: 0.4, 4: 0.3}))
        assert report.breakpoint == 1
        assert report.envelope_up_to is None
        assert report.degradation_slope < 0.0

    def test_noisy_curve_is_monotone_fitted(self) -> None:
        # Raw validity rises at hops=4 (noise); the isotonic fit must
        # not let a lucky level push the breakpoint later.
        report = analyze(obs_for({1: 1.0, 2: 0.7, 4: 0.99, 8: 0.6, 16: 0.5}))
        fitted = [c.fitted_validity for c in report.levels]
        assert fitted == sorted(fitted, reverse=True)
        assert report.breakpoint == 2

    def test_axis_selection_reads_declared_axis(self) -> None:
        rows = []
        for distractors, validity in [(0, 1.0), (5, 0.95), (20, 0.5)]:
            for _ in range(5):
                rows.append(
                    DepthObservation(
                        axes=ComplexityAxes(
                            hops=2, constraints=0, steps=2, distractors=distractors
                        ),
                        correct=True,
                        contradictions=0,
                        step_validity=validity,
                    )
                )
        report = analyze(rows, ComplexityAxis.DISTRACTORS)
        assert report.breakpoint == 20
        assert report.envelope_up_to == 5


class TestRefusals:
    def test_thin_level_refused_never_dropped(self) -> None:
        rows = obs_for(BASE)[:-1]
        with pytest.raises(DepthScalingError, match="thin level|fewer"):
            analyze(rows, ComplexityAxis.HOPS)

    def test_too_few_levels_refused(self) -> None:
        with pytest.raises(DepthScalingError, match="distinct"):
            analyze(obs_for({1: 1.0, 2: 0.5}), ComplexityAxis.HOPS)

    def test_empty_refused(self) -> None:
        with pytest.raises(DepthScalingError, match="no observations"):
            analyze([], ComplexityAxis.HOPS)

    def test_degenerate_alpha_refused(self) -> None:
        with pytest.raises(DepthScalingError, match="alpha"):
            DepthPolicy(alpha=0.9)
        with pytest.raises(DepthScalingError, match="alpha"):
            DepthPolicy(alpha=0.0)

    def test_invalid_observation_refused(self) -> None:
        with pytest.raises(DepthScalingError):
            DepthObservation(
                axes=ComplexityAxes(hops=1, constraints=0, steps=1, distractors=0),
                correct=True,
                contradictions=-1,
                step_validity=1.0,
            )
        with pytest.raises(DepthScalingError):
            DepthObservation(
                axes=ComplexityAxes(hops=1, constraints=0, steps=1, distractors=0),
                correct=True,
                contradictions=0,
                step_validity=1.5,
            )


class TestRegressionGate:
    def test_higher_accuracy_earlier_breakpoint_fails(self) -> None:
        baseline = analyze(obs_for(BASE, correct=False), ComplexityAxis.HOPS)
        candidate = analyze(
            obs_for({1: 1.0, 2: 1.0, 4: 0.8, 8: 0.79, 16: 0.78}, correct=True),
            model="m2",
        )
        assert candidate.mean_accuracy > baseline.mean_accuracy
        verdict = check_depth_regression(baseline, candidate)
        assert not verdict.passed
        assert any("breakpoint regressed" in r for r in verdict.reasons)

    def test_steeper_slope_fails_even_at_same_breakpoint(self) -> None:
        baseline = analyze(obs_for(BASE), ComplexityAxis.HOPS)
        candidate = analyze(
            obs_for({1: 1.0, 2: 1.0, 4: 0.95, 8: 0.2, 16: 0.1}), model="m2"
        )
        assert candidate.breakpoint == baseline.breakpoint
        verdict = check_depth_regression(baseline, candidate)
        assert not verdict.passed
        assert any("slope steepened" in r for r in verdict.reasons)

    def test_improvement_passes(self) -> None:
        baseline = analyze(obs_for(BASE), ComplexityAxis.HOPS)
        candidate = analyze(
            obs_for({1: 1.0, 2: 1.0, 4: 0.99, 8: 0.95, 16: 0.6}), model="m2"
        )
        assert check_depth_regression(baseline, candidate).passed

    def test_bare_accuracy_refused_as_gate_input(self) -> None:
        with pytest.raises(SingleAccuracyError):
            require_depth_report(0.97)
        with pytest.raises(SingleAccuracyError):
            require_depth_report({"accuracy": 0.97})
        baseline = analyze(obs_for(BASE), ComplexityAxis.HOPS)
        with pytest.raises(SingleAccuracyError):
            check_depth_regression(baseline, 0.99)  # type: ignore[arg-type]

    def test_incomparable_sweeps_refused(self) -> None:
        baseline = analyze(obs_for(BASE), ComplexityAxis.HOPS)
        other_levels = analyze(obs_for({1: 1.0, 3: 0.95, 9: 0.5}), model="m2")
        with pytest.raises(DepthScalingError, match="incomparable"):
            check_depth_regression(baseline, other_levels)
        other_policy = analyze(
            obs_for(BASE), policy=DepthPolicy(alpha=0.2), model="m2"
        )
        with pytest.raises(DepthScalingError, match="incomparable"):
            check_depth_regression(baseline, other_policy)


class TestChainTasks:
    def test_generator_is_deterministic_and_grounded(self) -> None:
        axes = ComplexityAxes(hops=4, constraints=2, steps=4, distractors=3)
        task = generate_chain_task(axes, seed=7)
        assert task == generate_chain_task(axes, seed=7)
        assert task.answer == task.step_values[-1]
        assert len(task.step_values) == 4
        perfect = "\n".join(
            [f"step {i}: {v}" for i, v in enumerate(task.step_values, start=1)]
            + [f"answer: {task.answer}"]
        )
        scored = score_chain_response(task, perfect)
        assert scored.correct and scored.step_validity == 1.0
        assert scored.contradictions == 0

    def test_contradictions_are_deterministic_rechecks(self) -> None:
        task = generate_chain_task(
            ComplexityAxes(hops=2, constraints=0, steps=2, distractors=0), seed=3
        )
        first, second = task.step_values
        response = (
            f"step 1: {first}\nstep 1: {first + 5}\n"
            f"step 2: {second}\nanswer: {second + 1}"
        )
        scored = score_chain_response(task, response)
        # One duplicated step with a different value, one final answer
        # disagreeing with the response's own last step.
        assert scored.contradictions == 2
        assert not scored.correct
        assert scored.step_validity == 0.5

    def test_hops_cannot_exceed_steps(self) -> None:
        with pytest.raises(DepthScalingError, match="hops"):
            generate_chain_task(
                ComplexityAxes(hops=5, constraints=0, steps=2, distractors=0), seed=1
            )


class TestFingerprintAndJson:
    def test_verify_round_trip_and_tamper_evidence(self) -> None:
        rows = obs_for(BASE)
        report = analyze(rows, ComplexityAxis.HOPS)
        assert verify_depth_report(report, rows)
        tampered = rows[:-1] + [
            DepthObservation(
                axes=rows[-1].axes, correct=True, contradictions=0, step_validity=1.0
            )
        ]
        assert not verify_depth_report(report, tampered)

    def test_json_boundary_is_strict(self) -> None:
        rows = obs_for(BASE)
        payload = json.loads(json.dumps([r.to_dict() for r in rows]))
        assert depth_observations_from_json(payload) == rows
        bad = json.loads(json.dumps(payload))
        bad[0]["surprise"] = 1
        with pytest.raises(DepthScalingError, match="unknown keys"):
            depth_observations_from_json(bad)
        bad2 = json.loads(json.dumps(payload))
        bad2[0]["correct"] = 1  # int is not bool at this boundary
        with pytest.raises(DepthScalingError, match="bool"):
            depth_observations_from_json(bad2)
        with pytest.raises(DepthScalingError, match="list"):
            depth_observations_from_json({"observations": payload})


class TestCli:
    def test_cli_example_and_regression_exit_codes(self, tmp_path: Path) -> None:
        example = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "depth-observations.json"
        )
        assert cmd_depth(["--observations", str(example), "--axis", "hops",
                          "--model", "m1", "--task-family", "synthetic-chain"]) == 0
        stronger = tmp_path / "baseline.json"
        stronger_rows = [
            DepthObservation(
                axes=ComplexityAxes(hops=lv, constraints=1, steps=16, distractors=2),
                correct=True, contradictions=0, step_validity=1.0,
            )
            for lv in LEVELS
            for _ in range(6)
        ]
        stronger.write_text(
            json.dumps([r.to_dict() for r in stronger_rows]),
            encoding="utf-8",
        )
        assert (
            cmd_depth(
                [
                    "--observations",
                    str(example),
                    "--axis",
                    "hops",
                    "--baseline-observations",
                    str(stronger),
                    "--model",
                    "m1",
                    "--baseline-model",
                    "m0",
                    "--baseline-task-family",
                    "synthetic-chain",
                    "--task-family",
                    "synthetic-chain",
                ]
            )
            == 1
        )

    def test_cli_bad_input_exit_2(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text('[{"axes": {}}]', encoding="utf-8")
        assert cmd_depth(["--observations", str(bad), "--model", "m",
                          "--task-family", "f"]) == 2
        assert cmd_depth([]) == 2
        assert cmd_depth(["--observations", str(bad), "--axis", "nope",
                          "--model", "m", "--task-family", "f"]) == 2


@given(
    validities=st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        min_size=3,
        max_size=8,
    )
)
@settings(max_examples=60, deadline=None)
def test_property_fitted_curve_monotone_and_breakpoint_consistent(
    validities: list[float],
) -> None:
    rows = obs_for({i + 1: v for i, v in enumerate(validities)})
    report = analyze(rows, ComplexityAxis.HOPS)
    fitted = [c.fitted_validity for c in report.levels]
    assert fitted == sorted(fitted, reverse=True)
    assert report.degradation_slope <= 0.0
    floor = report.policy.validity_floor
    for curve in report.levels:
        if report.breakpoint is not None and curve.level < report.breakpoint:
            assert curve.fitted_validity >= floor
        if curve.level == report.breakpoint:
            assert curve.fitted_validity < floor
    if report.breakpoint is None:
        assert all(c.fitted_validity >= floor for c in report.levels)
        assert report.envelope_up_to == report.levels[-1].level


class TestCriticRegressions:
    """Defects found by the three isolated critiques of PR #171."""

    def test_dominating_candidate_passes_despite_steeper_slope(self) -> None:
        baseline = analyze(obs_for({1: 1.0, 2: 0.89, 4: 0.88, 8: 0.87, 16: 0.86}))
        candidate = analyze(
            obs_for({1: 1.0, 2: 1.0, 4: 0.99, 8: 0.95, 16: 0.86}), model="m2"
        )
        assert candidate.breakpoint == 16 and baseline.breakpoint == 2
        assert candidate.degradation_slope < baseline.degradation_slope
        assert check_depth_regression(baseline, candidate).passed

    def test_confounded_sweep_refused(self) -> None:
        rows = obs_for(BASE)
        rows[0] = DepthObservation(
            axes=ComplexityAxes(hops=1, constraints=0, steps=16, distractors=50),
            correct=True, contradictions=0, step_validity=1.0,
        )
        with pytest.raises(DepthScalingError, match="confounded"):
            analyze(rows)

    def test_fixed_axes_mismatch_refused_by_gate(self) -> None:
        baseline = analyze(obs_for(BASE))
        rows = [
            DepthObservation(
                axes=ComplexityAxes(hops=r.axes.hops, constraints=0, steps=16,
                                    distractors=50),
                correct=r.correct, contradictions=r.contradictions,
                step_validity=r.step_validity,
            )
            for r in obs_for(BASE)
        ]
        candidate = analyze(rows, model="m2")
        with pytest.raises(DepthScalingError, match="incomparable"):
            check_depth_regression(baseline, candidate)

    def test_cross_family_refused_and_identity_required(self) -> None:
        baseline = analyze(obs_for(BASE))
        candidate = analyze(obs_for(BASE), model="m2", task_family="other-family")
        with pytest.raises(DepthScalingError, match="incomparable"):
            check_depth_regression(baseline, candidate)
        with pytest.raises(DepthScalingError, match="identity"):
            analyze(obs_for(BASE), model="  ")
        report = analyze(obs_for(BASE))
        assert report.model == "m1" and report.task_family == "synthetic-chain"
        assert report.to_dict()["fixed_axes"] == {
            "constraints": 0, "steps": 16, "distractors": 0,
        }
        assert "alpha=0.1" in report.summary() and "n>=5/level" in report.summary()

    def test_forged_report_cannot_be_constructed(self) -> None:
        from agenteval_bench.depth_scaling import DepthReport, LevelCurve

        levels = tuple(
            LevelCurve(level=lv, n=5, accuracy=0.0, contradiction_rate=1.0,
                       mean_contradictions=1.0, validity=0.1, fitted_validity=0.1)
            for lv in (1, 2, 4)
        )
        with pytest.raises(DepthScalingError, match="breakpoint"):
            DepthReport(
                model="m", task_family="f", axis=ComplexityAxis.HOPS,
                fixed_axes=(("constraints", 0), ("steps", 16), ("distractors", 0)),
                policy=DepthPolicy(), levels=levels, breakpoint=None,
                envelope_up_to=4, degradation_slope=0.0, mean_accuracy=0.0,
                fingerprint="0" * 64,
            )

    def test_contradiction_collapse_fails_gate(self) -> None:
        baseline = analyze(obs_for(BASE))
        rows = [
            DepthObservation(axes=r.axes, correct=r.correct, contradictions=3,
                             step_validity=r.step_validity)
            for r in obs_for(BASE)
        ]
        candidate = analyze(rows, model="m2")
        verdict = check_depth_regression(baseline, candidate)
        assert not verdict.passed
        assert any("contradiction rate regressed" in r for r in verdict.reasons)

    def test_nan_and_inf_policy_refused(self) -> None:
        with pytest.raises(DepthScalingError):
            DepthPolicy(slope_tolerance=float("nan"))
        with pytest.raises(DepthScalingError):
            DepthPolicy(alpha=float("inf"))
        with pytest.raises(DepthScalingError):
            DepthPolicy(contradiction_tolerance=float("nan"))

    def test_generator_hops_is_dependency_depth(self) -> None:
        shallow = generate_chain_task(
            ComplexityAxes(hops=1, constraints=0, steps=8, distractors=0), seed=5
        )
        deep = generate_chain_task(
            ComplexityAxes(hops=8, constraints=0, steps=8, distractors=0), seed=5
        )
        assert max(shallow.step_depths) == 1
        assert max(deep.step_depths) == 8
        assert shallow.prompt != deep.prompt

    def test_constraint_has_slack_and_is_checked(self) -> None:
        task = generate_chain_task(
            ComplexityAxes(hops=2, constraints=1, steps=2, distractors=0), seed=3
        )
        (step_index, bound), = task.constraints
        # Slack, not tight: the bound must not leak the exact value.
        assert task.step_values[step_index - 1] < bound
        assert str(task.step_values[step_index - 1]) not in [
            line.rsplit(" ", 1)[-1].rstrip(".")
            for line in task.prompt.splitlines()
            if line.startswith("Constraint:")
        ]
        lines = [
            f"step {i}: {v + (10 if i == step_index else 0)}"
            for i, v in enumerate(task.step_values, start=1)
        ]
        lines.append(f"answer: {task.answer}")
        scored = score_chain_response(task, "\n".join(lines))
        assert scored.contradictions >= 1
        assert scored.step_validity < 1.0
        with pytest.raises(DepthScalingError, match="constraints"):
            generate_chain_task(
                ComplexityAxes(hops=1, constraints=3, steps=2, distractors=0), seed=1
            )

    def test_scorer_token_boundary_and_contradicted_answer(self) -> None:
        task = generate_chain_task(
            ComplexityAxes(hops=1, constraints=0, steps=1, distractors=0), seed=3
        )
        decimal = score_chain_response(
            task, f"step 1: {task.answer}.9\nanswer: {task.answer}.9"
        )
        assert not decimal.correct and decimal.step_validity == 0.0
        contradicted = score_chain_response(
            task,
            f"step 1: {task.answer}\nanswer: {task.answer + 1}\n"
            f"answer: {task.answer}",
        )
        assert not contradicted.correct
        assert contradicted.contradictions >= 1

    def test_cli_unknown_flag_and_missing_identity_exit_2(self, tmp_path: Path) -> None:
        example = (
            Path(__file__).resolve().parents[1]
            / "examples" / "depth-observations.json"
        )
        base = ["--observations", str(example), "--model", "m",
                "--task-family", "synthetic-chain"]
        assert cmd_depth([*base, "--baseline-observation", "x.json"]) == 2
        assert cmd_depth(["--observations", str(example)]) == 2
        assert cmd_depth([*base, "--baseline-observations", str(example)]) == 2


class TestRound2Regressions:
    """Defects found by the round-2 architecture and product critiques."""

    def test_raw_fitted_contradiction_cannot_be_constructed(self) -> None:
        from agenteval_bench.depth_scaling import DepthReport, LevelCurve

        levels = tuple(
            LevelCurve(level=lv, n=5, accuracy=1.0, contradiction_rate=0.0,
                       mean_contradictions=0.0, validity=0.0, fitted_validity=1.0)
            for lv in (1, 2, 4)
        )
        with pytest.raises(DepthScalingError, match="isotonic"):
            DepthReport(
                model="m", task_family="f", axis=ComplexityAxis.HOPS,
                fixed_axes=(("constraints", 0), ("steps", 16), ("distractors", 0)),
                policy=DepthPolicy(), levels=levels, breakpoint=None,
                envelope_up_to=4, degradation_slope=0.0, mean_accuracy=1.0,
                fingerprint="0" * 64,
            )

    def test_mean_contradiction_collapse_fails_gate(self) -> None:
        def rows(per_obs: int) -> list[DepthObservation]:
            return [
                DepthObservation(axes=r.axes, correct=r.correct,
                                 contradictions=per_obs,
                                 step_validity=r.step_validity)
                for r in obs_for(BASE)
            ]

        baseline = analyze(rows(1))
        candidate = analyze(rows(100), model="m2")
        verdict = check_depth_regression(baseline, candidate)
        assert not verdict.passed
        assert any("mean contradictions regressed" in r for r in verdict.reasons)

    def test_impossible_complexity_vector_refused(self) -> None:
        with pytest.raises(DepthScalingError, match="cannot exceed"):
            ComplexityAxes(hops=32, constraints=0, steps=2, distractors=0)
        with pytest.raises(DepthScalingError, match="cannot exceed"):
            ComplexityAxes(hops=1, constraints=99, steps=2, distractors=0)

    def test_scorer_comma_and_exponent_forms_do_not_parse(self) -> None:
        task = generate_chain_task(
            ComplexityAxes(hops=1, constraints=0, steps=1, distractors=0), seed=3
        )
        for form in (f"{task.answer},900", f"{task.answer}e3"):
            scored = score_chain_response(task, f"step 1: {form}\nanswer: {form}")
            assert not scored.correct and scored.step_validity == 0.0

    def test_cli_baseline_identity_in_payload_and_flag_value(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        example = (
            Path(__file__).resolve().parents[1]
            / "examples" / "depth-observations.json"
        )
        out = tmp_path / "report.json"
        code = cmd_depth([
            "--observations", str(example), "--axis", "hops",
            "--model", "m1", "--task-family", "synthetic-chain",
            "--baseline-observations", str(example),
            "--baseline-model", "m0", "--baseline-task-family",
            "synthetic-chain", "--out", str(out), "--json",
        ])
        assert code == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["baseline"]["model"] == "m0"
        assert payload["report"]["model"] == "m1"
        # A flag where a value belongs is bad input, not a model name.
        assert cmd_depth([
            "--observations", str(example), "--model", "--json",
            "--task-family", "synthetic-chain",
        ]) == 2
        # Baseline family asserted separately: mismatch refused.
        assert cmd_depth([
            "--observations", str(example), "--model", "m1",
            "--task-family", "synthetic-chain",
            "--baseline-observations", str(example),
            "--baseline-model", "m0", "--baseline-task-family", "other",
        ]) == 2


class TestRound3Regressions:
    def test_raw_validity_collapse_fails_gate(self) -> None:
        baseline = analyze(obs_for({1: 0.6, 2: 0.6, 4: 0.6}))
        candidate = analyze(obs_for({1: 1.0, 2: 0.2, 4: 1.0}), model="m2")
        verdict = check_depth_regression(baseline, candidate)
        assert not verdict.passed
        assert any("raw validity regressed" in r for r in verdict.reasons)

    def test_scorer_sentence_punctuation_and_expressions(self) -> None:
        task = generate_chain_task(
            ComplexityAxes(hops=2, constraints=0, steps=2, distractors=0), seed=3
        )
        a, b = task.step_values
        perfect = score_chain_response(
            task, f"step 1: {a}.\nstep 2: {b}.\nanswer: {b}."
        )
        assert perfect.correct and perfect.step_validity == 1.0
        commas = score_chain_response(
            task, f"step 1: {a}, step 2: {b}, answer: {b}"
        )
        assert commas.correct and commas.step_validity == 1.0
        for expr in (f"{a}-0", f"{a}+0", f"{a}*1", f"{a}/1"):
            scored = score_chain_response(
                task, f"step 1: {expr}\nstep 2: {b}\nanswer: {b}"
            )
            assert scored.step_validity == 0.5, expr

    def test_cli_baseline_family_required_and_help(self, tmp_path: Path) -> None:
        example = (
            Path(__file__).resolve().parents[1]
            / "examples" / "depth-observations.json"
        )
        assert cmd_depth(["--help"]) == 0
        assert cmd_depth([
            "--observations", str(example), "--model", "m1",
            "--task-family", "synthetic-chain",
            "--baseline-observations", str(example),
            "--baseline-model", "m0",
        ]) == 2
        assert cmd_depth([
            "--observations", str(example), "--model", "m1",
            "--model", "m2", "--task-family", "synthetic-chain",
        ]) == 2
