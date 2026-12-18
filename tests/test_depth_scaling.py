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
                    axes=ComplexityAxes(hops=level, constraints=0, steps=level, distractors=0),
                    correct=correct,
                    contradictions=0 if validity >= 0.9 else 1,
                    step_validity=validity,
                )
            )
    return rows


BASE = {1: 1.0, 2: 1.0, 4: 0.95, 8: 0.6, 16: 0.3}


class TestBreakpoint:
    def test_breakpoint_and_certified_envelope(self) -> None:
        report = analyze_depth(obs_for(BASE), ComplexityAxis.HOPS)
        assert report.breakpoint == 8
        assert report.certified_up_to == 4
        assert report.degradation_slope < 0.0
        assert [c.level for c in report.levels] == list(LEVELS)
        # Three curves travel together, never accuracy alone.
        for curve in report.levels:
            assert 0.0 <= curve.accuracy <= 1.0
            assert 0.0 <= curve.contradiction_rate <= 1.0
            assert 0.0 <= curve.fitted_validity <= 1.0
        assert report.to_dict()["mean_accuracy_is_gate"] is False

    def test_never_collapses_certifies_only_to_largest_swept(self) -> None:
        report = analyze_depth(
            obs_for({1: 1.0, 2: 0.99, 4: 0.95, 8: 0.92}), ComplexityAxis.HOPS
        )
        assert report.breakpoint is None
        assert report.certified_up_to == 8
        assert "no claim beyond" in report.summary()

    def test_collapses_immediately_certifies_nothing(self) -> None:
        report = analyze_depth(
            obs_for({1: 0.5, 2: 0.4, 4: 0.3}), ComplexityAxis.HOPS
        )
        assert report.breakpoint == 1
        assert report.certified_up_to is None
        assert report.degradation_slope < 0.0

    def test_noisy_curve_is_monotone_fitted(self) -> None:
        # Raw validity rises at hops=4 (noise); the isotonic fit must
        # not let a lucky level push the breakpoint later.
        report = analyze_depth(
            obs_for({1: 1.0, 2: 0.7, 4: 0.99, 8: 0.6, 16: 0.5}),
            ComplexityAxis.HOPS,
        )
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
        report = analyze_depth(rows, ComplexityAxis.DISTRACTORS)
        assert report.breakpoint == 20
        assert report.certified_up_to == 5


class TestRefusals:
    def test_thin_level_refused_never_dropped(self) -> None:
        rows = obs_for(BASE)[:-1]
        with pytest.raises(DepthScalingError, match="thin level|fewer"):
            analyze_depth(rows, ComplexityAxis.HOPS)

    def test_too_few_levels_refused(self) -> None:
        with pytest.raises(DepthScalingError, match="distinct"):
            analyze_depth(obs_for({1: 1.0, 2: 0.5}), ComplexityAxis.HOPS)

    def test_empty_refused(self) -> None:
        with pytest.raises(DepthScalingError, match="no observations"):
            analyze_depth([], ComplexityAxis.HOPS)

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
        baseline = analyze_depth(obs_for(BASE, correct=False), ComplexityAxis.HOPS)
        candidate = analyze_depth(
            obs_for({1: 1.0, 2: 1.0, 4: 0.8, 8: 0.79, 16: 0.78}, correct=True),
            ComplexityAxis.HOPS,
        )
        assert candidate.mean_accuracy > baseline.mean_accuracy
        verdict = check_depth_regression(baseline, candidate)
        assert not verdict.passed
        assert any("breakpoint regressed" in r for r in verdict.reasons)

    def test_steeper_slope_fails_even_at_same_breakpoint(self) -> None:
        baseline = analyze_depth(obs_for(BASE), ComplexityAxis.HOPS)
        candidate = analyze_depth(
            obs_for({1: 1.0, 2: 1.0, 4: 0.95, 8: 0.2, 16: 0.1}),
            ComplexityAxis.HOPS,
        )
        assert candidate.breakpoint == baseline.breakpoint
        verdict = check_depth_regression(baseline, candidate)
        assert not verdict.passed
        assert any("slope steepened" in r for r in verdict.reasons)

    def test_improvement_passes(self) -> None:
        baseline = analyze_depth(obs_for(BASE), ComplexityAxis.HOPS)
        candidate = analyze_depth(
            obs_for({1: 1.0, 2: 1.0, 4: 0.99, 8: 0.95, 16: 0.6}),
            ComplexityAxis.HOPS,
        )
        assert check_depth_regression(baseline, candidate).passed

    def test_bare_accuracy_refused_as_gate_input(self) -> None:
        with pytest.raises(SingleAccuracyError):
            require_depth_report(0.97)
        with pytest.raises(SingleAccuracyError):
            require_depth_report({"accuracy": 0.97})
        baseline = analyze_depth(obs_for(BASE), ComplexityAxis.HOPS)
        with pytest.raises(SingleAccuracyError):
            check_depth_regression(baseline, 0.99)  # type: ignore[arg-type]

    def test_incomparable_sweeps_refused(self) -> None:
        baseline = analyze_depth(obs_for(BASE), ComplexityAxis.HOPS)
        other_levels = analyze_depth(
            obs_for({1: 1.0, 3: 0.95, 9: 0.5}), ComplexityAxis.HOPS
        )
        with pytest.raises(DepthScalingError, match="incomparable"):
            check_depth_regression(baseline, other_levels)
        other_policy = analyze_depth(
            obs_for(BASE), ComplexityAxis.HOPS, DepthPolicy(alpha=0.2)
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
        report = analyze_depth(rows, ComplexityAxis.HOPS)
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
        assert cmd_depth(["--observations", str(example), "--axis", "hops"]) == 0
        stronger = tmp_path / "baseline.json"
        stronger.write_text(
            json.dumps(
                [r.to_dict() for r in obs_for({lv: 1.0 for lv in LEVELS}, per_level=6)]
            ),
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
                ]
            )
            == 1
        )

    def test_cli_bad_input_exit_2(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text('[{"axes": {}}]', encoding="utf-8")
        assert cmd_depth(["--observations", str(bad)]) == 2
        assert cmd_depth([]) == 2
        assert cmd_depth(["--observations", str(bad), "--axis", "nope"]) == 2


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
    report = analyze_depth(rows, ComplexityAxis.HOPS)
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
        assert report.certified_up_to == report.levels[-1].level
