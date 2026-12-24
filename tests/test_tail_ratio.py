"""Tail-ratio gate (arena#107): the tail decides, never the mean."""

from __future__ import annotations

import json

import pytest

from agenteval_bench import cli
from agenteval_bench.tail_ratio import (
    ComparisonClass,
    LatencyRecord,
    LatencySummary,
    ReportedLatency,
    TailBreach,
    TailGateResult,
    TailPolicy,
    TailRatioError,
    TailSignal,
    TailVerdict,
    case_from_json,
    compare_tail_gate,
    evaluate_tail_gate,
    summarize_latencies,
    validate_reported_latency,
)

POLICY = TailPolicy(sla_p99_ms=200.0, max_tail_ratio=3.0, min_samples=100)


def _records(values, slice_name="chat", prefix="case"):
    return tuple(
        LatencyRecord(f"{prefix}-{i}", float(v), slice_name)
        for i, v in enumerate(values)
    )


def _system_a():
    return _records([95.0] * 50 + [105.0] * 50, prefix="case")


def _system_b():
    fast = [57.89473684210526] * 95
    return _records(fast + [500.0] * 5, prefix="case")


class TestChapterPair:
    def test_mean_gate_crowns_b_tail_gate_rejects_b(self):
        a = evaluate_tail_gate(_system_a(), POLICY)
        b = evaluate_tail_gate(_system_b(), POLICY)
        assert b.summary.mean_ms < a.summary.mean_ms  # mean prefers B
        assert a.verdict is TailVerdict.PASS
        assert b.verdict is TailVerdict.FAIL
        assert TailBreach.SLA_P99 in b.breaches
        assert TailBreach.TAIL_RATIO in b.breaches
        assert TailSignal.TAIL_PATHOLOGY in b.signals
        assert b.summary.p99_ms == 500.0

    def test_improved_mean_with_breached_tail_is_regression(self):
        comparison = compare_tail_gate(_system_a(), _system_b(), POLICY)
        assert comparison.mean_delta_ms < 0
        assert comparison.classification is ComparisonClass.REGRESSION
        assert comparison.is_regression

    def test_ratio_breach_without_sla_breach_is_named_signal(self):
        policy = TailPolicy(sla_p99_ms=10_000.0, max_tail_ratio=3.0)
        result = evaluate_tail_gate(_system_b(), policy)
        assert result.verdict is TailVerdict.FAIL
        assert result.breaches == (TailBreach.TAIL_RATIO,)
        assert result.signals == (TailSignal.TAIL_PATHOLOGY,)

    def test_sla_breach_without_ratio_breach(self):
        records = _records([300.0] * 100)
        result = evaluate_tail_gate(records, POLICY)
        assert result.verdict is TailVerdict.FAIL
        assert result.breaches == (TailBreach.SLA_P99,)
        assert result.signals == ()

    def test_bounds_are_inclusive(self):
        records = _records([100.0] * 98 + [200.0, 200.0])
        # p50=100, p99=200, ratio=2; set bounds exactly at the values.
        policy = TailPolicy(sla_p99_ms=200.0, max_tail_ratio=2.0)
        assert evaluate_tail_gate(records, policy).verdict is TailVerdict.PASS


class TestSliceAttribution:
    def test_declared_slow_slice_attributed_headline_still_fails(self):
        fast = _records([50.0] * 90, slice_name="chat", prefix="fast")
        slow = _records([800.0] * 10, slice_name="batch-export", prefix="slow")
        policy = TailPolicy(sla_p99_ms=1000.0, max_tail_ratio=3.0)
        result = evaluate_tail_gate(fast + slow, policy)
        assert result.verdict is TailVerdict.FAIL
        assert result.worst_slice == "batch-export"
        by_name = {s.slice_name: s for s in result.slices}
        assert by_name["batch-export"].tail_share == 1.0
        assert by_name["batch-export"].summary.p99_ms == 800.0
        assert by_name["chat"].tail_share == 0.0
        assert by_name["chat"].summary.tail_ratio == 1.0

    def test_slices_sorted_worst_first(self):
        a = _records([10.0] * 50, slice_name="a", prefix="a")
        b = _records([10.0] * 45 + [900.0] * 5, slice_name="b", prefix="b")
        result = evaluate_tail_gate(a + b, POLICY)
        assert result.slices[0].slice_name == "b"


class TestPercentiles:
    def test_nearest_rank_over_full_set(self):
        summary = summarize_latencies(_records(range(1, 101)))
        assert summary.n == 100
        assert summary.p50_ms == 50.0
        assert summary.p95_ms == 95.0
        assert summary.p99_ms == 99.0
        assert summary.mean_ms == 50.5
        assert summary.tail_ratio == pytest.approx(99 / 50)

    def test_insufficient_samples_unknown_never_pass(self):
        result = evaluate_tail_gate(_records([100.0] * 50), POLICY)
        assert result.verdict is TailVerdict.UNKNOWN
        assert TailSignal.INSUFFICIENT_SAMPLES in result.signals
        assert not result.passed

    def test_min_samples_floor_refused(self):
        with pytest.raises(TailRatioError):
            TailPolicy(sla_p99_ms=200.0, max_tail_ratio=3.0, min_samples=1)


class TestReportedValidation:
    def test_mean_without_percentiles_refused(self):
        with pytest.raises(TailRatioError, match="without"):
            validate_reported_latency(ReportedLatency(mean_ms=80.0), _system_b())

    def test_partial_percentiles_refused(self):
        reported = ReportedLatency(mean_ms=80.0, p50_ms=57.9, p99_ms=500.0)
        with pytest.raises(TailRatioError, match="p95_ms"):
            validate_reported_latency(reported, _system_b())

    def test_tampered_percentile_refused(self):
        summary = summarize_latencies(_system_b())
        reported = ReportedLatency(
            mean_ms=summary.mean_ms, p50_ms=summary.p50_ms,
            p95_ms=summary.p95_ms, p99_ms=60.0, tail_ratio=1.0,
        )
        with pytest.raises(TailRatioError, match="disagrees"):
            validate_reported_latency(reported, _system_b())

    def test_honest_report_validates(self):
        summary = summarize_latencies(_system_a())
        reported = ReportedLatency(
            mean_ms=summary.mean_ms, p50_ms=summary.p50_ms,
            p95_ms=summary.p95_ms, p99_ms=summary.p99_ms,
            tail_ratio=summary.tail_ratio,
        )
        assert validate_reported_latency(reported, _system_a()) == summary


class TestBoundaryAttacks:
    @pytest.mark.parametrize(
        "bad",
        [0.0, -1.0, float("nan"), float("inf"), True, "100", None, 1e13, 1e-9],
    )
    def test_latency_values_refused(self, bad):
        with pytest.raises(TailRatioError):
            LatencyRecord("c", bad, "chat")

    def test_huge_int_latency_refused_not_overflow(self):
        with pytest.raises(TailRatioError):
            LatencyRecord("c", 10**400, "chat")

    def test_float_subclass_refused(self):
        class Evil(float):
            pass

        with pytest.raises(TailRatioError):
            LatencyRecord("c", Evil(100.0), "chat")

    def test_duplicate_case_id_refused(self):
        records = (LatencyRecord("x", 10.0, "s"), LatencyRecord("x", 10.0, "s"))
        with pytest.raises(TailRatioError, match="duplicate"):
            evaluate_tail_gate(records, POLICY)

    def test_empty_records_refused(self):
        with pytest.raises(TailRatioError):
            evaluate_tail_gate((), POLICY)

    def test_policy_attacks_refused(self):
        with pytest.raises(TailRatioError):
            TailPolicy(sla_p99_ms=float("inf"), max_tail_ratio=3.0)
        with pytest.raises(TailRatioError):
            TailPolicy(sla_p99_ms=200.0, max_tail_ratio=0.5)
        with pytest.raises(TailRatioError):
            TailPolicy(sla_p99_ms=200.0, max_tail_ratio=True)
        with pytest.raises(TailRatioError):
            TailPolicy(sla_p99_ms=200.0, max_tail_ratio=3.0, min_samples=True)

    def test_extreme_ratio_stays_finite(self):
        records = _records([1e-6] * 98 + [1e12, 1e12])
        summary = summarize_latencies(records)
        assert summary.tail_ratio == pytest.approx(1e18)
        json.dumps(summary.to_dict())  # must stay JSON-finite


def _case_doc(**overrides):
    doc = {
        "policy": {"sla_p99_ms": 200, "max_tail_ratio": 3.0, "min_samples": 100},
        "records": [
            {"case_id": f"c-{i}", "latency_ms": 100, "slice": "chat"}
            for i in range(100)
        ],
    }
    doc.update(overrides)
    return doc


class TestJsonBoundary:
    def test_round_trip(self):
        case = case_from_json(json.dumps(_case_doc()))
        assert evaluate_tail_gate(case.records, case.policy).passed

    def test_duplicate_keys_refused(self):
        text = '{"policy": {}, "policy": {}, "records": []}'
        with pytest.raises(TailRatioError, match="duplicate"):
            case_from_json(text)

    @pytest.mark.parametrize("const", ["NaN", "Infinity", "-Infinity"])
    def test_non_finite_constants_refused(self, const):
        doc = json.dumps(_case_doc()).replace('"latency_ms": 100', f'"latency_ms": {const}', 1)
        with pytest.raises(TailRatioError):
            case_from_json(doc)

    def test_huge_int_literal_refused(self):
        doc = json.dumps(_case_doc()).replace(
            '"latency_ms": 100', '"latency_ms": ' + "1" + "0" * 400, 1
        )
        with pytest.raises(TailRatioError):
            case_from_json(doc)

    def test_deep_nesting_refused_not_recursion_crash(self):
        with pytest.raises(TailRatioError):
            case_from_json("[" * 10000 + "]" * 10000)

    def test_unknown_and_missing_keys_refused(self):
        with pytest.raises(TailRatioError, match="unknown"):
            case_from_json(json.dumps(_case_doc(extra=1)))
        doc = _case_doc()
        del doc["records"][0]["slice"]
        with pytest.raises(TailRatioError, match="missing"):
            case_from_json(json.dumps(doc))

    def test_bool_latency_refused(self):
        doc = _case_doc()
        doc["records"][0]["latency_ms"] = True
        with pytest.raises(TailRatioError):
            case_from_json(json.dumps(doc))

    def test_mean_only_reported_refused_at_load(self):
        doc = _case_doc(reported={"mean_ms": 100})
        with pytest.raises(TailRatioError, match="without"):
            case_from_json(json.dumps(doc))


def _run_cli(argv, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["agenteval-bench", *argv])
    try:
        cli.main()
        captured = capsys.readouterr()
        return 0, captured.out, captured.err
    except SystemExit as e:
        captured = capsys.readouterr()
        return e.code or 0, captured.out, captured.err


class TestCli:
    def test_pass_exit_0(self, tmp_path, monkeypatch, capsys):
        path = tmp_path / "case.json"
        path.write_text(json.dumps(_case_doc()))
        code, out, _ = _run_cli(
            ["tail-ratio", "--case", str(path)], monkeypatch, capsys
        )
        assert code == 0
        assert "tail-ratio verdict: pass" in out
        assert "tail_ratio_p99_p50: 1.0000" in out

    def test_fail_exit_1(self, tmp_path, monkeypatch, capsys):
        doc = _case_doc()
        for record in doc["records"][-5:]:
            record["latency_ms"] = 500
        path = tmp_path / "case.json"
        path.write_text(json.dumps(doc))
        code, out, _ = _run_cli(
            ["tail-ratio", "--case", str(path), "--json"], monkeypatch, capsys
        )
        assert code == 1
        payload = json.loads(out)
        assert payload["verdict"] == "fail"
        assert "tail-pathology" in payload["signals"]

    def test_bad_input_exit_2_no_traceback(self, tmp_path, monkeypatch, capsys):
        path = tmp_path / "case.json"
        path.write_text('{"policy": {}, "policy": {}}')
        code, _, err = _run_cli(
            ["tail-ratio", "--case", str(path)], monkeypatch, capsys
        )
        assert code == 2
        assert "Traceback" not in err

    def test_unknown_exit_2(self, tmp_path, monkeypatch, capsys):
        doc = _case_doc()
        doc["records"] = doc["records"][:50]
        path = tmp_path / "case.json"
        path.write_text(json.dumps(doc))
        code, out, _ = _run_cli(
            ["tail-ratio", "--case", str(path)], monkeypatch, capsys
        )
        assert code == 2
        assert "verdict: unknown" in out


class TestRound1Findings:
    def test_surrogate_label_refused(self):
        with pytest.raises(TailRatioError):
            LatencyRecord("c", 100.0, "chat\ud800")
        doc = _case_doc()
        text = json.dumps(doc).replace('"chat"', '"chat\\ud800"', 1)
        with pytest.raises(TailRatioError):
            case_from_json(text)

    def test_whitespace_and_equals_labels_refused(self):
        for bad in ("batch export", "x=1", " chat", "chat "):
            with pytest.raises(TailRatioError):
                LatencyRecord("c", 100.0, bad)

    def test_breach_below_min_samples_still_fails(self):
        result = evaluate_tail_gate(_records([500.0] * 99), POLICY)
        assert result.verdict is TailVerdict.FAIL
        assert TailBreach.SLA_P99 in result.breaches
        assert TailSignal.INSUFFICIENT_SAMPLES in result.signals

    def test_improved_mean_breached_tail_below_min_is_regression(self):
        baseline = _records([100.0] * 99, prefix="case")
        candidate = _records([50.0] * 94 + [500.0] * 5, prefix="case")
        comparison = compare_tail_gate(baseline, candidate, POLICY)
        assert comparison.classification is ComparisonClass.REGRESSION

    def test_huge_int_api_refusal_is_typed(self):
        with pytest.raises(TailRatioError):
            LatencyRecord("c", 10**10000, "chat")
        with pytest.raises(TailRatioError):
            TailPolicy(200.0, 3.0, min_samples=10**10000)

    def test_mutated_record_revalidated(self):
        record = LatencyRecord("c", 100.0, "chat")
        object.__setattr__(record, "latency_ms", float("inf"))
        with pytest.raises(TailRatioError):
            evaluate_tail_gate((record,) * 100, POLICY)
        record2 = LatencyRecord("c", 100.0, "chat")
        object.__setattr__(record2, "latency_ms", True)
        with pytest.raises(TailRatioError):
            summarize_latencies((record2,))

    def test_worst_slice_by_excess_not_count(self):
        fast = _records([100.0] * 900, slice_name="fast", prefix="f")
        mild = _records([301.0] * 60, slice_name="many-mild", prefix="m")
        catastrophic = _records(
            [1e9] * 40, slice_name="few-catastrophic", prefix="x"
        )
        policy = TailPolicy(sla_p99_ms=10000.0, max_tail_ratio=3.0)
        result = evaluate_tail_gate(fast + mild + catastrophic, policy)
        assert result.worst_slice == "few-catastrophic"

    def test_sla_only_breach_names_worst_slice(self):
        result = evaluate_tail_gate(_records([300.0] * 100), POLICY)
        assert result.breaches == (TailBreach.SLA_P99,)
        assert result.worst_slice == "chat"

    def test_illegal_result_state_not_constructible(self):
        result = evaluate_tail_gate(_system_b(), POLICY)
        with pytest.raises(TailRatioError):
            TailGateResult(
                verdict=TailVerdict.PASS,
                summary=result.summary,
                policy=result.policy,
                breaches=result.breaches,
                signals=result.signals,
                slices=result.slices,
                worst_slice=result.worst_slice,
                reason="forged pass",
            )

    def test_both_fail_tail_worsening_is_regression(self):
        baseline = _records([100.0] * 95 + [500.0] * 5, prefix="case")
        candidate = _records([100.0] * 95 + [15000.0] * 5, prefix="case")
        comparison = compare_tail_gate(baseline, candidate, POLICY)
        assert comparison.classification is ComparisonClass.REGRESSION

    def test_both_pass_tail_worsening_not_improvement(self):
        baseline = _records([100.0] * 100, prefix="case")
        candidate = _records([90.0] * 98 + [199.0, 199.0], prefix="case")
        comparison = compare_tail_gate(baseline, candidate, POLICY)
        assert comparison.candidate.verdict is TailVerdict.PASS
        assert comparison.classification is not ComparisonClass.IMPROVEMENT

    def test_mismatched_workloads_refused(self):
        baseline = _records([100.0] * 100, prefix="a")
        candidate = _records([100.0] * 100, prefix="b")
        with pytest.raises(TailRatioError, match="same case"):
            compare_tail_gate(baseline, candidate, POLICY)

    def test_declared_slices_and_expected_samples(self):
        policy = TailPolicy(
            sla_p99_ms=200.0, max_tail_ratio=3.0,
            expected_samples=100, declared_slices=("chat",),
        )
        with pytest.raises(TailRatioError, match="undeclared"):
            evaluate_tail_gate(
                _records([100.0] * 100, slice_name="surprise"), policy
            )
        short = evaluate_tail_gate(_records([100.0] * 100)[:100], policy)
        assert short.verdict is TailVerdict.PASS
        incomplete_policy = TailPolicy(
            sla_p99_ms=200.0, max_tail_ratio=3.0, expected_samples=200
        )
        incomplete = evaluate_tail_gate(_records([100.0] * 100), incomplete_policy)
        assert incomplete.verdict is TailVerdict.UNKNOWN
        assert TailSignal.INCOMPLETE_RECORDS in incomplete.signals

    def test_min_samples_floor_is_100(self):
        with pytest.raises(TailRatioError):
            TailPolicy(sla_p99_ms=200.0, max_tail_ratio=3.0, min_samples=50)

    def test_sla_max_gates_top_percent(self):
        records = _records([100.0] * 99 + [1e9])
        assert evaluate_tail_gate(records, POLICY).verdict is TailVerdict.PASS
        policy = TailPolicy(
            sla_p99_ms=200.0, max_tail_ratio=3.0, sla_max_ms=1000.0
        )
        result = evaluate_tail_gate(records, policy)
        assert result.verdict is TailVerdict.FAIL
        assert TailBreach.MAX_LATENCY in result.breaches


class TestRound2Findings:
    def test_cli_mismatched_baseline_exit_2(self, tmp_path, monkeypatch, capsys):
        doc = _case_doc()
        doc["baseline_records"] = [
            {"case_id": f"other-{i}", "latency_ms": 100, "slice": "chat"}
            for i in range(100)
        ]
        path = tmp_path / "case.json"
        path.write_text(json.dumps(doc))
        code, _, err = _run_cli(
            ["tail-ratio", "--case", str(path)], monkeypatch, capsys
        )
        assert code == 2
        assert "Traceback" not in err

    def test_impossible_summary_refused(self):
        with pytest.raises(TailRatioError):
            LatencySummary(
                n=100, mean_ms=1e12, p50_ms=100, p95_ms=100,
                p99_ms=100, max_ms=100,
            )
        with pytest.raises(TailRatioError):
            LatencySummary(
                n=1, mean_ms=5, p50_ms=5, p95_ms=6, p99_ms=6, max_ms=6
            )

    def test_forged_slice_inside_pass_refused(self):
        from agenteval_bench.tail_ratio import TailSliceSummary

        summary = LatencySummary(
            n=100, mean_ms=100, p50_ms=100, p95_ms=100, p99_ms=100, max_ms=100
        )
        forged = TailSliceSummary(
            slice_name="chat",
            summary=LatencySummary(
                n=100, mean_ms=1e9, p50_ms=100, p95_ms=100,
                p99_ms=1e12, max_ms=1e12,
            ),
            tail_records=0, tail_share=0.0, tail_excess_share=0.0,
        )
        with pytest.raises(TailRatioError):
            TailGateResult(
                verdict=TailVerdict.PASS, summary=summary, policy=POLICY,
                breaches=(), signals=(), slices=(forged,),
                worst_slice=None, reason="forged",
            )

    def test_mutable_breaches_list_refused(self):
        result = evaluate_tail_gate(_system_a(), POLICY)
        with pytest.raises(TailRatioError):
            TailGateResult(
                verdict=result.verdict, summary=result.summary,
                policy=result.policy, breaches=[], signals=result.signals,
                slices=result.slices, worst_slice=None, reason="x",
            )

    def test_mutated_reported_nan_refused(self):
        summary = summarize_latencies(_system_b())
        reported = ReportedLatency(
            mean_ms=summary.mean_ms, p50_ms=summary.p50_ms,
            p95_ms=summary.p95_ms, p99_ms=summary.p99_ms,
            tail_ratio=summary.tail_ratio,
        )
        object.__setattr__(reported, "p99_ms", float("nan"))
        with pytest.raises(TailRatioError):
            validate_reported_latency(reported, _system_b())

    def test_ratio_attribution_not_contaminated_by_sla(self):
        fast = _records([100.0] * 60, slice_name="fast", prefix="f")
        mild = _records([290.0] * 35, slice_name="mild", prefix="m")
        cat = _records([1000.0] * 5, slice_name="cat", prefix="x")
        policy = TailPolicy(sla_p99_ms=110.0, max_tail_ratio=3.0)
        result = evaluate_tail_gate(fast + mild + cat, policy)
        assert result.worst_slice == "cat"

    def test_max_only_breach_attributed(self):
        records = _records([100.0] * 99 + [1000.0], slice_name="chat")
        policy = TailPolicy(
            sla_p99_ms=10000.0, max_tail_ratio=3.0, sla_max_ms=150.0
        )
        result = evaluate_tail_gate(records, policy)
        assert result.breaches == (TailBreach.MAX_LATENCY,)
        assert result.worst_slice == "chat"

    def test_excess_records_and_missing_declared_slice_unknown(self):
        policy = TailPolicy(
            sla_p99_ms=200.0, max_tail_ratio=3.0, expected_samples=100
        )
        diluted = _records([57.9] * 995 + [500.0] * 5)
        result = evaluate_tail_gate(diluted, policy)
        assert result.verdict is TailVerdict.UNKNOWN
        declared = TailPolicy(
            sla_p99_ms=200.0, max_tail_ratio=3.0,
            declared_slices=("chat", "batch-export"),
        )
        absent = evaluate_tail_gate(_records([100.0] * 100), declared)
        assert absent.verdict is TailVerdict.UNKNOWN

    def test_decimal_bound_inclusive(self):
        records = _records([0.3] * 98 + [0.9, 0.9])
        policy = TailPolicy(sla_p99_ms=10.0, max_tail_ratio=3.0)
        assert evaluate_tail_gate(records, policy).verdict is TailVerdict.PASS

    def test_forged_empty_objects_typed(self):
        forged = object.__new__(LatencyRecord)
        with pytest.raises(TailRatioError):
            summarize_latencies((forged,))
        with pytest.raises(TailRatioError):
            compare_tail_gate(_system_a(), _system_a(), "x")  # type: ignore[arg-type]

    def test_identical_sides_cannot_be_improvement(self):
        from agenteval_bench.tail_ratio import TailComparison

        result = evaluate_tail_gate(_system_a(), POLICY)
        with pytest.raises(TailRatioError):
            TailComparison(
                classification=ComparisonClass.IMPROVEMENT,
                baseline=result, candidate=result,
            )
