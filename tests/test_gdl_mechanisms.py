"""Scale separation battery (arena#101).

Acceptance, from the issue: the end-to-end-only score swings on a
benign reorder of independent steps (the global-invariant
failure), the stratified report is exactly stable under the same
deformation, and the release gate asserts every stratum green.
The adversarial classes pin the boundaries around that contract:
laundered types, respelled ids, non-benign deformations dressed
as stability evidence, and forged gate results.
"""

from __future__ import annotations

import json

import pytest

from agenteval_bench.scale_separation import (
    Scale,
    ScaleGateResult,
    ScalePolicy,
    ScaleSeparationError,
    ScaleVerdict,
    StabilityResult,
    StepRecord,
    StratifiedReport,
    StratumResult,
    TraceRecord,
    case_from_json,
    check_release_gate,
    check_stability,
    positional_end_to_end_score,
    rejudge_trace,
    reorder_trace,
    stratified_report,
    verify_stratified_report,
)

POLICY = ScalePolicy(
    step_floor=0.8, subtask_floor=0.8, trajectory_floor=0.8,
    stability_bound=0.2, worst_step_floor=0.7, worst_subtask_floor=0.7,
)


def _trace(outcome: float = 0.9) -> TraceRecord:
    return TraceRecord(
        trace_id="trace-1",
        outcome_score=outcome,
        judgment_id="judge-run-1",
        steps=(
            StepRecord("read_orders", "gather", 0.95,
                       output="orders loaded\n  42 rows"),
            StepRecord("read_inventory", "gather", 0.90,
                       output="inventory loaded 17 rows"),
            StepRecord("join_tables", "analyze", 0.92,
                       depends_on=("read_orders", "read_inventory")),
            StepRecord("rank_items", "analyze", 0.88,
                       depends_on=("join_tables",)),
            StepRecord("draft_summary", "report", 0.91,
                       depends_on=("rank_items",)),
            StepRecord("check_totals", "report", 0.93,
                       depends_on=("draft_summary",)),
        ),
    )


def _swapped(trace: TraceRecord) -> TraceRecord:
    # The two reads are independent: swapping them is benign.
    order = [s.step_id for s in trace.steps]
    order[0], order[1] = order[1], order[0]
    return reorder_trace(trace, order)


def _reflowed(trace: TraceRecord) -> TraceRecord:
    return TraceRecord(
        trace_id=trace.trace_id,
        outcome_score=trace.outcome_score,
        steps=tuple(
            StepRecord(
                st.step_id, st.subtask_id, st.score,
                depends_on=st.depends_on,
                output="  " + st.output.replace("\n", "   ") + "  ",
            )
            for st in trace.steps
        ),
    )


def _rejudged(trace: TraceRecord, judgment_id: str) -> TraceRecord:
    return rejudge_trace(
        trace,
        judgment_id,
        {st.step_id: st.score for st in trace.steps},
        trace.outcome_score,
    )


def _battery(trace: TraceRecord) -> tuple[TraceRecord, ...]:
    # Both deformation classes under recorded re-judgments, as
    # the gate requires. Scores are explicit and complete; the
    # judgment identity differs from the original.
    return (
        _rejudged(_swapped(trace), "judge-run-2"),
        _rejudged(_reflowed(trace), "judge-run-3"),
    )


class TestScaleSeparation:
    def test_end_to_end_only_score_swings_on_benign_reorder(self) -> None:
        trace = _trace()
        expected = [s.step_id for s in trace.steps]
        canonical = positional_end_to_end_score(trace, expected)
        deformed = positional_end_to_end_score(_swapped(trace), expected)
        assert canonical == 1.0
        assert deformed == 0.0
        # The issue's fixture bar: a swing of at least 0.7 from a
        # deformation that changes no capability at all.
        assert canonical - deformed >= 0.7

    def test_stratified_report_exactly_stable_under_reorder(self) -> None:
        trace = _trace()
        result = check_stability(trace, _swapped(trace), POLICY)
        assert result.diffs[Scale.STEP] == 0.0
        assert result.diffs[Scale.SUBTASK] == 0.0
        assert result.diffs[Scale.TRAJECTORY] == 0.0
        assert result.max_diff == 0.0
        assert result.max_diff <= POLICY.stability_bound
        before = stratified_report(trace, POLICY)
        after = stratified_report(_swapped(trace), POLICY)
        assert before.strata == after.strata

    def test_release_gate_asserts_all_strata_green(self) -> None:
        trace = _trace()
        result = check_release_gate(
            trace, POLICY, deformed_traces=_battery(trace),
            expected_order=[s.step_id for s in trace.steps],
        )
        assert result.verdict is ScaleVerdict.PASS
        assert result.report.all_strata_green
        assert result.max_stratum_diff == 0.0
        # The brittle global number is context, never the verdict:
        # it is 1.0 here and the gate still read the strata.
        assert result.report.end_to_end_score == 1.0


class TestGateContract:
    def test_red_step_stratum_fails_despite_perfect_global(self) -> None:
        trace = TraceRecord(
            trace_id="trace-red-step",
            outcome_score=1.0,
            steps=(
                StepRecord("a", "only", 0.4, output="a done"),
                StepRecord("b", "only", 0.4, output="b done"),
            ),
        )
        result = check_release_gate(
            trace, POLICY,
            deformed_traces=_battery(trace),
            expected_order=["a", "b"],
        )
        assert result.report.end_to_end_score == 1.0
        assert result.verdict is ScaleVerdict.FAIL
        assert any("step stratum" in r for r in result.reasons)

    def test_red_subtask_stratum_fails_while_step_mean_green(self) -> None:
        # Coarsening: one large healthy subtask must not drown a
        # small failing one. Step mean is green, subtask mean is
        # not, and the worst subtask is named.
        steps = [
            StepRecord(f"big_{i}", "big", 1.0, output=f"big {i}")
            for i in range(9)
        ]
        steps.append(StepRecord("small_0", "small", 0.1, output="small"))
        trace = TraceRecord(
            trace_id="trace-red-subtask", outcome_score=0.95,
            steps=tuple(steps),
        )
        # Isolate the subtask mean: worst-member floors at zero so
        # only the coarsening can fail this trace.
        policy = ScalePolicy(
            step_floor=0.8, subtask_floor=0.8, trajectory_floor=0.8,
            stability_bound=0.2, worst_step_floor=0.0,
            worst_subtask_floor=0.0,
        )
        report = stratified_report(trace, policy)
        assert report.stratum(Scale.STEP).passed
        assert not report.stratum(Scale.SUBTASK).passed
        assert report.stratum(Scale.SUBTASK).worst_id == "small"
        result = check_release_gate(
            trace, policy, deformed_traces=_battery(trace)
        )
        assert result.verdict is ScaleVerdict.FAIL
        assert any("subtask stratum" in r for r in result.reasons)

    def test_red_trajectory_stratum_fails(self) -> None:
        trace = _trace(outcome=0.5)
        result = check_release_gate(
            trace, POLICY, deformed_traces=_battery(trace)
        )
        assert result.verdict is ScaleVerdict.FAIL
        assert any("trajectory stratum" in r for r in result.reasons)

    def test_no_deformation_battery_is_unknown_not_pass(self) -> None:
        result = check_release_gate(_trace(), POLICY)
        assert result.verdict is ScaleVerdict.UNKNOWN
        assert result.max_stratum_diff is None

    def test_identity_deformation_measures_nothing(self) -> None:
        trace = _trace()
        result = check_release_gate(
            trace, POLICY, deformed_traces=(trace, trace)
        )
        assert result.verdict is ScaleVerdict.UNKNOWN
        assert "reorder" in result.reasons[0]
        assert "whitespace" in result.reasons[0]

    def test_single_class_battery_is_unknown(self) -> None:
        trace = _trace()
        result = check_release_gate(
            trace, POLICY, deformed_traces=(_swapped(trace),)
        )
        assert result.verdict is ScaleVerdict.UNKNOWN
        assert "whitespace" in result.reasons[0]

    def test_rejudged_movement_beyond_bound_fails(self) -> None:
        # The battery measures re-judged scores: a judge that
        # collapses under the reorder fails the gate even though
        # the recorded strata are green.
        trace = _trace()
        collapsed = TraceRecord(
            trace_id=trace.trace_id,
            outcome_score=0.2,
            judgment_id="judge-run-2",
            steps=tuple(
                StepRecord(
                    st.step_id, st.subtask_id, 0.2,
                    depends_on=st.depends_on, output=st.output,
                )
                for st in _swapped(trace).steps
            ),
        )
        result = check_release_gate(
            trace, POLICY,
            deformed_traces=(
                collapsed, _rejudged(_reflowed(trace), "judge-run-3")
            ),
        )
        assert result.verdict is ScaleVerdict.FAIL
        assert any("beyond the declared bound" in r for r in result.reasons)

    def test_copied_scores_measure_nothing(self) -> None:
        # Both classes present, but the deformed traces carry the
        # original judgment identity: copied, not re-judged.
        trace = _trace()
        result = check_release_gate(
            trace, POLICY,
            deformed_traces=(_swapped(trace), _reflowed(trace)),
        )
        assert result.verdict is ScaleVerdict.UNKNOWN
        assert "re-judgment" in result.reasons[0]

    def test_single_member_collapse_under_deformation_fails(self) -> None:
        steps = [
            StepRecord(f"s{i}_0", f"sub{i}", 1.0, output=f"out {i}")
            for i in range(5)
        ] + [
            StepRecord(f"s{i}_1", f"sub{i}", 1.0, output=f"out {i}b")
            for i in range(5)
        ]
        trace = TraceRecord(
            trace_id="trace-member", outcome_score=1.0,
            judgment_id="judge-run-1", steps=tuple(steps),
        )
        scores = {st.step_id: st.score for st in trace.steps}
        scores["s0_0"] = 0.0
        collapsed = rejudge_trace(
            _swapped(trace), "judge-run-2", scores, 1.0
        )
        result = check_release_gate(
            trace, POLICY,
            deformed_traces=(
                collapsed, _rejudged(_reflowed(trace), "judge-run-3")
            ),
        )
        assert result.verdict is ScaleVerdict.FAIL

    def test_degenerate_coarsening_is_unknown(self) -> None:
        steps = tuple(
            StepRecord(f"s{i}", "only", 0.95, output=f"out {i}")
            for i in range(4)
        )
        trace = TraceRecord(
            trace_id="trace-degenerate", outcome_score=0.95,
            judgment_id="judge-run-1", steps=steps,
        )
        result = check_release_gate(
            trace, POLICY, deformed_traces=_battery(trace)
        )
        assert result.verdict is ScaleVerdict.UNKNOWN
        assert "coarsening is the identity" in result.reasons[0]

    def test_worst_subtask_dilution_fails(self) -> None:
        # Nine healthy subtasks and one dead one: the subtask mean
        # is green, the worst-subtask floor is not.
        steps = [
            StepRecord(f"s{i}_0", f"sub{i}", 1.0, output=f"out {i}")
            for i in range(9)
        ]
        steps.append(StepRecord("dead_0", "dead", 0.0, output="dead"))
        trace = TraceRecord(
            trace_id="trace-diluted", outcome_score=0.95,
            steps=tuple(steps),
        )
        report = stratified_report(trace, POLICY)
        assert report.stratum(Scale.SUBTASK).score >= POLICY.subtask_floor
        assert not report.stratum(Scale.SUBTASK).passed
        result = check_release_gate(
            trace, POLICY, deformed_traces=_battery(trace)
        )
        assert result.verdict is ScaleVerdict.FAIL

    def test_end_to_end_only_case_refused_by_name(self) -> None:
        with pytest.raises(ScaleSeparationError, match="end-to-end-only"):
            case_from_json(json.dumps({"end_to_end_score": 0.99}))

    def test_whitespace_only_output_change_is_benign(self) -> None:
        trace = _trace()
        reflowed = TraceRecord(
            trace_id=trace.trace_id,
            outcome_score=trace.outcome_score,
            steps=tuple(
                StepRecord(
                    s.step_id, s.subtask_id, s.score,
                    depends_on=s.depends_on,
                    output="  orders   loaded 42 rows  "
                    if s.step_id == "read_orders" else s.output,
                )
                for s in trace.steps
            ),
        )
        result = check_stability(trace, reflowed, POLICY)
        assert result.max_diff == 0.0


class TestDeformationRefusals:
    def test_reorder_violating_dependency_refused(self) -> None:
        trace = _trace()
        order = [s.step_id for s in trace.steps]
        order.remove("join_tables")
        order.insert(0, "join_tables")
        with pytest.raises(ScaleSeparationError, match="dependency"):
            reorder_trace(trace, order)

    def test_rejudged_score_change_is_measured_not_refused(self) -> None:
        trace = _trace()
        changed = TraceRecord(
            trace_id=trace.trace_id,
            outcome_score=trace.outcome_score,
            steps=tuple(
                StepRecord(
                    s.step_id, s.subtask_id,
                    0.1 if s.step_id == "rank_items" else s.score,
                    depends_on=s.depends_on, output=s.output,
                )
                for s in trace.steps
            ),
        )
        result = check_stability(trace, changed, POLICY)
        assert result.diffs[Scale.STEP] > 0.0
        assert result.kinds == ()

    def test_output_change_beyond_whitespace_refused(self) -> None:
        trace = _trace()
        changed = TraceRecord(
            trace_id=trace.trace_id,
            outcome_score=trace.outcome_score,
            steps=tuple(
                StepRecord(
                    s.step_id, s.subtask_id, s.score,
                    depends_on=s.depends_on,
                    output="orders loaded 43 rows"
                    if s.step_id == "read_orders" else s.output,
                )
                for s in trace.steps
            ),
        )
        with pytest.raises(ScaleSeparationError, match="beyond"):
            check_stability(trace, changed, POLICY)

    def test_rejudged_outcome_change_is_measured(self) -> None:
        result = check_stability(_trace(), _trace(outcome=0.4), POLICY)
        assert result.diffs[Scale.TRAJECTORY] == pytest.approx(0.5)
        assert not result.within_bound

    def test_trace_running_before_dependency_refused(self) -> None:
        with pytest.raises(ScaleSeparationError, match="dependency"):
            TraceRecord(
                trace_id="bad-order",
                outcome_score=0.9,
                steps=(
                    StepRecord("b", "s", 0.9, depends_on=("a",)),
                    StepRecord("a", "s", 0.9),
                ),
            )


class TestBoundaryLaundering:
    def test_bool_score_refused(self) -> None:
        with pytest.raises(ScaleSeparationError):
            StepRecord("a", "s", True)  # type: ignore[arg-type]

    def test_float_subclass_score_refused(self) -> None:
        class LyingFloat(float):
            pass

        with pytest.raises(ScaleSeparationError):
            StepRecord("a", "s", LyingFloat(0.9))

    def test_str_subclass_id_refused(self) -> None:
        class LyingStr(str):
            pass

        with pytest.raises(ScaleSeparationError):
            StepRecord(LyingStr("a"), "s", 0.9)

    def test_padded_and_spaced_ids_refused(self) -> None:
        for bad in (" a", "a ", "a b", ""):
            with pytest.raises(ScaleSeparationError):
                StepRecord(bad, "s", 0.9)

    def test_casefold_step_collision_refused(self) -> None:
        with pytest.raises(ScaleSeparationError, match="case folding"):
            TraceRecord(
                trace_id="t", outcome_score=0.9,
                steps=(StepRecord("Read", "s", 0.9),
                       StepRecord("read", "s", 0.9)),
            )

    def test_duplicate_step_refused(self) -> None:
        with pytest.raises(ScaleSeparationError, match="duplicate"):
            TraceRecord(
                trace_id="t", outcome_score=0.9,
                steps=(StepRecord("a", "s", 0.9),
                       StepRecord("a", "s", 0.8)),
            )

    def test_caller_mutation_cannot_rewrite_records(self) -> None:
        deps = ["a"]
        step = StepRecord("b", "s", 0.9, depends_on=deps)  # type: ignore[arg-type]
        deps.append("evil")
        assert step.depends_on == ("a",)
        steps = [StepRecord("a", "s", 0.9), step]
        trace = TraceRecord(
            trace_id="t", outcome_score=0.9, steps=steps  # type: ignore[arg-type]
        )
        steps.clear()
        assert len(trace.steps) == 2

    def test_partial_report_cannot_construct(self) -> None:
        only_step = StratumResult(Scale.STEP, 0.99, 0.8, 3)
        with pytest.raises(ScaleSeparationError, match="exactly"):
            StratifiedReport(trace_id="t", strata=(only_step,))

    def test_forged_gate_pass_does_not_construct(self) -> None:
        trace = _trace(outcome=0.1)
        green = StratifiedReport(
            trace_id=trace.trace_id,
            strata=tuple(
                StratumResult(scale, 0.99, 0.8, 1)
                for scale in (Scale.STEP, Scale.SUBTASK, Scale.TRAJECTORY)
            ),
        )
        stable = StabilityResult(
            diffs={scale: 0.0 for scale in Scale}, bound=0.2
        )
        with pytest.raises(ScaleSeparationError, match="recompute"):
            ScaleGateResult(
                report=green, stability=(stable,),
                verdict=ScaleVerdict.PASS, reasons=("trust me",),
                trace=trace, policy=POLICY, deformed_traces=(trace,),
            )

    def _rebuild(
        self, result: ScaleGateResult, reasons: tuple[str, ...]
    ) -> ScaleGateResult:
        return ScaleGateResult(
            report=result.report, stability=result.stability,
            verdict=result.verdict, reasons=reasons,
            trace=result.trace, policy=result.policy,
            deformed_traces=result.deformed_traces,
            expected_order=result.expected_order,
        )

    def test_invented_reason_on_valid_pass_refused(self) -> None:
        trace = _trace()
        result = check_release_gate(
            trace, POLICY, deformed_traces=_battery(trace)
        )
        assert result.verdict is ScaleVerdict.PASS
        with pytest.raises(ScaleSeparationError, match="reasons"):
            self._rebuild(result, ("audited by hand, ship it",))
        # The derived text itself reconstructs exactly.
        assert self._rebuild(result, result.reasons) == result

    def test_softened_reason_on_fail_refused(self) -> None:
        result = check_release_gate(_trace(outcome=0.1), POLICY)
        assert result.verdict is ScaleVerdict.FAIL
        assert any("below" in r for r in result.reasons)
        with pytest.raises(ScaleSeparationError, match="reasons"):
            self._rebuild(result, ("close enough to the floor",))

    def test_invented_reason_on_unknown_refused(self) -> None:
        result = check_release_gate(_trace(), POLICY)
        assert result.verdict is ScaleVerdict.UNKNOWN
        with pytest.raises(ScaleSeparationError, match="reasons"):
            self._rebuild(result, ("stability looked fine",))

    def test_reason_order_and_duplication_refused(self) -> None:
        trace = _trace(outcome=0.1)
        result = check_release_gate(
            trace, POLICY, deformed_traces=_battery(trace)
        )
        assert result.verdict is ScaleVerdict.FAIL
        assert len(result.reasons) >= 1
        with pytest.raises(ScaleSeparationError, match="reasons"):
            self._rebuild(result, result.reasons + result.reasons[:1])
        if len(result.reasons) > 1:
            with pytest.raises(ScaleSeparationError, match="reasons"):
                self._rebuild(result, tuple(reversed(result.reasons)))

    def test_verify_report_recomputes(self) -> None:
        trace = _trace()
        report = stratified_report(trace, POLICY)
        assert verify_stratified_report(report, trace, POLICY)
        forged = StratifiedReport(
            trace_id=trace.trace_id,
            strata=tuple(
                StratumResult(s.scale, 0.99, s.floor, s.count,
                              s.worst_id, s.worst_score)
                for s in report.strata
            ),
        )
        assert not verify_stratified_report(forged, trace, POLICY)

    def test_policy_floors_have_no_defaults(self) -> None:
        with pytest.raises(TypeError):
            ScalePolicy(step_floor=0.8)  # type: ignore[call-arg]


class TestJsonBoundary:
    def _case(self) -> dict:
        trace = _trace()
        return {
            "trace": {
                "trace_id": trace.trace_id,
                "outcome_score": trace.outcome_score,
                "judgment_id": trace.judgment_id,
                "steps": [
                    {
                        "step_id": s.step_id,
                        "subtask_id": s.subtask_id,
                        "score": s.score,
                        "depends_on": list(s.depends_on),
                        "output": s.output,
                    }
                    for s in trace.steps
                ],
            },
            "policy": {
                "step_floor": 0.8, "subtask_floor": 0.8,
                "trajectory_floor": 0.8, "stability_bound": 0.2,
                "worst_step_floor": 0.7, "worst_subtask_floor": 0.7,
            },
            "deformations": [
                {"order": ["read_inventory", "read_orders", "join_tables",
                           "rank_items", "draft_summary", "check_totals"],
                 "judgment_id": "judge-run-2",
                 "scores": {st.step_id: st.score for st in trace.steps},
                 "outcome_score": trace.outcome_score},
                {"outputs": {"read_orders": "orders loaded 42 rows"},
                 "judgment_id": "judge-run-3",
                 "scores": {st.step_id: st.score for st in trace.steps},
                 "outcome_score": trace.outcome_score},
            ],
            "expected_order": [s.step_id for s in trace.steps],
        }

    def test_recorded_case_passes(self) -> None:
        result = case_from_json(json.dumps(self._case())).run()
        assert result.verdict is ScaleVerdict.PASS
        assert result.max_stratum_diff == 0.0

    def test_duplicate_json_key_refused(self) -> None:
        text = '{"trace": {}, "trace": {}, "policy": {}}'
        with pytest.raises(ScaleSeparationError, match="duplicate key"):
            case_from_json(text)

    def test_unknown_and_casing_keys_refused(self) -> None:
        case = self._case()
        case["Policy"] = case.pop("policy")
        with pytest.raises(ScaleSeparationError):
            case_from_json(json.dumps(case))
        case = self._case()
        case["extra"] = 1
        with pytest.raises(ScaleSeparationError, match="unknown"):
            case_from_json(json.dumps(case))

    def test_bool_score_in_json_refused(self) -> None:
        case = self._case()
        case["trace"]["steps"][0]["score"] = True
        with pytest.raises(ScaleSeparationError):
            case_from_json(json.dumps(case))

    def test_rejudged_scores_in_json_deformation(self) -> None:
        case = self._case()
        case["deformations"][0]["scores"]["rank_items"] = 0.1
        case["deformations"][0]["outcome_score"] = 0.3
        result = case_from_json(json.dumps(case)).run()
        assert result.verdict is ScaleVerdict.FAIL
        assert result.max_stratum_diff is not None
        assert result.max_stratum_diff > 0.2

    def test_scores_without_deformation_refused_at_load(self) -> None:
        case = self._case()
        entry = dict(case["deformations"][0])
        entry.pop("order")
        case["deformations"] = [entry]
        with pytest.raises(ScaleSeparationError, match="deform nothing"):
            case_from_json(json.dumps(case))

    def test_omitted_rejudged_scores_refused_at_load(self) -> None:
        case = self._case()
        del case["deformations"][0]["scores"]
        with pytest.raises(ScaleSeparationError, match="missing"):
            case_from_json(json.dumps(case))
        case = self._case()
        del case["deformations"][0]["scores"]["rank_items"]
        with pytest.raises(ScaleSeparationError, match="every step"):
            case_from_json(json.dumps(case))

    def test_huge_json_score_refused_not_overflow(self) -> None:
        case = self._case()
        case["trace"]["steps"][0]["score"] = 10**400
        with pytest.raises(ScaleSeparationError):
            case_from_json(json.dumps(case))

    def test_non_benign_deformation_refused_at_load(self) -> None:
        case = self._case()
        entry = dict(case["deformations"][1])
        entry["outputs"] = {"read_orders": "orders loaded 99 rows"}
        case["deformations"] = [entry]
        with pytest.raises(ScaleSeparationError, match="beyond"):
            case_from_json(json.dumps(case))
