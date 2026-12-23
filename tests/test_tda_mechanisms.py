"""Failure-mode lens battery (arena#100).

Acceptance: same regime re-run yields zero novel edges; an injected
failure mode (5 retries, 5 tool errors, 20 turns) yields novel edges;
the naive pass rate stays above 0.5 on the same batch, proving the
aggregate is blind; an empty batch yields an empty graph, no crash.
Adversarial coverage: identity reuse, subclass and bool laundering at
the boundaries, hand-assembled inconsistent graphs and reports,
config-mismatch comparison, strict JSON authoring, and the declared
min_support knob staying on the record.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import pytest

from agenteval_bench.failure_mode_lens import (
    LensConfig,
    LensEdge,
    LensError,
    LensNode,
    LensReport,
    NerveGraph,
    TraceRecord,
    Verdict,
    audit_case,
    build_graph,
    case_from_json,
    compare_graphs,
    naive_pass_rate,
    render_summary,
)


def _healthy(prefix: str) -> tuple[TraceRecord, ...]:
    return tuple(
        TraceRecord(
            trace_id=f"{prefix}-{index}",
            retries=index % 2,
            tool_errors=(index // 3) % 2,
            turns=3 + index % 5,
            passed=index < 12,
        )
        for index in range(18)
    )


def _poisoned(prefix: str) -> tuple[TraceRecord, ...]:
    return tuple(
        TraceRecord(
            trace_id=f"{prefix}-{index}",
            retries=5,
            tool_errors=5,
            turns=20,
            passed=False,
        )
        for index in range(4)
    )


class TestFailureModeLens:
    def test_same_regime_rerun_zero_novel_edges(self) -> None:
        config = LensConfig()
        reference = build_graph(_healthy("ref"), config)
        candidate = build_graph(_healthy("cand"), config)
        report = compare_graphs(reference, candidate)
        assert report.novel_edges == ()
        assert report.novel_nodes == ()
        assert report.verdict is Verdict.PASS
        assert report.release_allowed

    def test_injected_failure_mode_novel_edges_flagged(self) -> None:
        config = LensConfig()
        reference = build_graph(_healthy("ref"), config)
        candidate = build_graph(_healthy("cand") + _poisoned("poison"), config)
        report = compare_graphs(reference, candidate)
        assert report.novel_edges != ()
        assert report.novel_nodes != ()
        assert report.verdict is Verdict.FAIL
        assert not report.release_allowed

    def test_naive_pass_rate_blind_on_poisoned_batch(self) -> None:
        config = LensConfig()
        candidate = build_graph(_healthy("cand") + _poisoned("poison"), config)
        assert candidate.trace_count == 22
        assert naive_pass_rate(candidate) > 0.5

    def test_empty_batch_empty_graph_no_crash(self) -> None:
        config = LensConfig()
        empty = build_graph((), config)
        assert empty.nodes == ()
        assert empty.edges == ()
        assert empty.trace_count == 0
        report = compare_graphs(build_graph(_healthy("ref"), config), empty)
        assert report.verdict is Verdict.UNKNOWN
        assert not report.release_allowed


class TestGateSemantics:
    def test_empty_reference_is_unknown_not_pass(self) -> None:
        config = LensConfig()
        report = compare_graphs(
            build_graph((), config), build_graph(_healthy("cand"), config)
        )
        assert report.verdict is Verdict.UNKNOWN
        assert report.novel_nodes != ()

    def test_missing_structure_reported_not_gated(self) -> None:
        config = LensConfig()
        reference = build_graph(_healthy("ref") + _poisoned("old"), config)
        candidate = build_graph(_healthy("cand"), config)
        report = compare_graphs(reference, candidate)
        assert report.verdict is Verdict.PASS
        assert report.missing_nodes != ()
        assert report.missing_edges != ()

    def test_config_mismatch_refuses_comparison(self) -> None:
        reference = build_graph(_healthy("ref"), LensConfig())
        candidate = build_graph(_healthy("cand"), LensConfig(resolution=4))
        with pytest.raises(LensError, match="different declared"):
            compare_graphs(reference, candidate)

    def test_int_and_float_config_values_are_one_instrument(self) -> None:
        reference = build_graph(_healthy("ref"), LensConfig(retry_weight=1))
        candidate = build_graph(_healthy("cand"), LensConfig(retry_weight=1.0))
        assert compare_graphs(reference, candidate).verdict is Verdict.PASS

    def test_overflow_regime_flagged_not_clamped(self) -> None:
        config = LensConfig()
        batch = _healthy("cand") + (
            TraceRecord("runaway-0", retries=40, tool_errors=40, turns=60,
                        passed=False),
        )
        report = compare_graphs(
            build_graph(_healthy("ref"), config), build_graph(batch, config)
        )
        assert report.verdict is Verdict.FAIL
        assert (config.resolution, 12) in report.novel_nodes

    def test_lens_max_is_covered_by_last_interval(self) -> None:
        config = LensConfig()
        at_max = (TraceRecord("edge-0", retries=6, tool_errors=6, turns=3,
                              passed=True),)
        graph = build_graph(at_max, config)
        assert graph.node_keys == frozenset({(config.resolution - 1, 0)})

    def test_min_support_is_declared_and_on_the_record(self) -> None:
        strict = LensConfig(min_support=5)
        reference = build_graph(_healthy("ref"), strict)
        candidate = build_graph(_healthy("cand") + _poisoned("poison"), strict)
        report = compare_graphs(reference, candidate)
        # Four poisoned traces sit below the declared support floor:
        # no novel structure, but the knob that hid them is in the
        # record and had to match the reference config exactly.
        assert report.verdict is Verdict.PASS
        assert report.to_dict()["config"]["min_support"] == 5  # type: ignore[index]

    def test_render_summary_names_novel_structure(self) -> None:
        config = LensConfig()
        report = compare_graphs(
            build_graph(_healthy("ref"), config),
            build_graph(_healthy("cand") + _poisoned("poison"), config),
        )
        summary = render_summary(report)
        assert "NOVEL_EDGE" in summary
        assert "human review required" in summary


class TestBoundaryDiscipline:
    def test_duplicate_trace_id_refused(self) -> None:
        record = TraceRecord("dup-0", retries=0, tool_errors=0, turns=3,
                             passed=True)
        with pytest.raises(LensError, match="duplicate trace_id"):
            build_graph((record, record))

    def test_bool_counts_refused(self) -> None:
        with pytest.raises(LensError, match="must be an integer"):
            TraceRecord("t-0", retries=True, tool_errors=0, turns=3,
                        passed=True)  # type: ignore[arg-type]

    def test_non_bool_passed_refused(self) -> None:
        with pytest.raises(LensError, match="passed must be a bool"):
            TraceRecord("t-0", retries=0, tool_errors=0, turns=3,
                        passed=1)  # type: ignore[arg-type]

    def test_subclass_record_refused(self) -> None:
        class SneakyRecord(TraceRecord):
            pass

        record = SneakyRecord("t-0", retries=0, tool_errors=0, turns=3,
                              passed=True)
        with pytest.raises(LensError, match="exact TraceRecord"):
            build_graph((record,))

    def test_subclass_config_refused(self) -> None:
        class SneakyConfig(LensConfig):
            pass

        with pytest.raises(LensError, match="exact LensConfig"):
            build_graph(_healthy("cand"), SneakyConfig())

    def test_subclass_graph_refused_in_compare(self) -> None:
        class SneakyGraph(NerveGraph):
            pass

        config = LensConfig()
        honest = build_graph(_healthy("ref"), config)
        sneaky = SneakyGraph(
            config=config,
            nodes=honest.nodes,
            edges=honest.edges,
            trace_count=honest.trace_count,
            passed_count=honest.passed_count,
        )
        with pytest.raises(LensError, match="exact NerveGraph"):
            compare_graphs(sneaky, honest)

    def test_zero_lens_refused(self) -> None:
        with pytest.raises(LensError, match="at least one lens weight"):
            LensConfig(retry_weight=0.0, error_weight=0.0)

    def test_overlap_above_bound_refused(self) -> None:
        with pytest.raises(LensError, match="overlap must be in"):
            LensConfig(overlap=0.9)

    def test_inverted_lens_range_refused(self) -> None:
        with pytest.raises(LensError, match="must exceed"):
            LensConfig(lens_min=12.0, lens_max=0.0)

    def test_hand_assembled_edge_to_missing_node_refused(self) -> None:
        config = LensConfig()
        node = LensNode(0, 0, ("t-0",))
        edge = LensEdge((0, 0), (1, 0), ("t-0",))
        with pytest.raises(LensError, match="is not a node"):
            NerveGraph(config, (node,), (edge,), trace_count=1, passed_count=1)

    def test_hand_assembled_shared_ids_must_be_members(self) -> None:
        config = LensConfig()
        nodes = (LensNode(0, 0, ("t-0",)), LensNode(1, 0, ("t-1",)))
        edge = LensEdge((0, 0), (1, 0), ("t-0",))
        with pytest.raises(LensError, match="members of both"):
            NerveGraph(config, nodes, (edge,), trace_count=2, passed_count=2)

    def test_sub_support_node_refused_in_graph(self) -> None:
        config = LensConfig(min_support=3)
        with pytest.raises(LensError, match="min_support"):
            NerveGraph(
                config,
                (LensNode(0, 0, ("t-0",)),),
                (),
                trace_count=1,
                passed_count=1,
            )

    def test_unsorted_nodes_refused(self) -> None:
        config = LensConfig()
        nodes = (LensNode(1, 0, ("t-1",)), LensNode(0, 0, ("t-0",)))
        with pytest.raises(LensError, match="sorted and unique"):
            NerveGraph(config, nodes, (), trace_count=2, passed_count=2)

    def test_replace_cannot_launder_a_pass(self) -> None:
        config = LensConfig()
        report = compare_graphs(
            build_graph(_healthy("ref"), config),
            build_graph(_healthy("cand") + _poisoned("poison"), config),
        )
        assert report.verdict is Verdict.FAIL
        with pytest.raises(LensError, match="PASS requires"):
            dataclasses.replace(report, verdict=Verdict.PASS)

    def test_report_unknown_must_be_empty_side(self) -> None:
        config = LensConfig()
        report = compare_graphs(
            build_graph(_healthy("ref"), config),
            build_graph(_healthy("cand"), config),
        )
        assert report.verdict is Verdict.PASS
        with pytest.raises(LensError, match="does not match"):
            dataclasses.replace(report, verdict=Verdict.UNKNOWN)

    def test_minted_pass_without_earning_graphs_refused(self) -> None:
        # The laundering path: PASS verdict, arbitrary counts and pass
        # rates, no novel structure claimed. The report is bound to
        # its graphs, so every field is re-derived and refused.
        config = LensConfig()
        reference = build_graph(_healthy("ref"), config)
        candidate = build_graph(_healthy("cand") + _poisoned("poison"), config)
        with pytest.raises(LensError, match="set difference"):
            LensReport(
                verdict=Verdict.PASS,
                config=config,
                reference=reference,
                candidate=candidate,
                reference_trace_count=18,
                candidate_trace_count=22,
                novel_nodes=(),
                novel_edges=(),
                missing_nodes=(),
                missing_edges=(),
                reference_pass_rate=12 / 18,
                candidate_pass_rate=12 / 22,
            )

    def test_report_counts_must_match_bound_graphs(self) -> None:
        config = LensConfig()
        report = compare_graphs(
            build_graph(_healthy("ref"), config),
            build_graph(_healthy("cand"), config),
        )
        with pytest.raises(LensError, match="trace counts must match"):
            dataclasses.replace(report, candidate_trace_count=999)
        with pytest.raises(LensError, match="pass rate"):
            dataclasses.replace(report, candidate_pass_rate=0.01)
        assert report.to_dict()["reference_graph"]["trace_count"] == 18  # type: ignore[index]

    def test_dropped_nerve_edge_refused(self) -> None:
        config = LensConfig()
        nodes = (LensNode(0, 0, ("a", "b")), LensNode(1, 0, ("a", "b")))
        with pytest.raises(LensError, match="complete nerve"):
            NerveGraph(config, nodes, (), trace_count=2, passed_count=2)

    def test_subset_shared_ids_refused(self) -> None:
        config = LensConfig()
        nodes = (LensNode(0, 0, ("a", "b")), LensNode(1, 0, ("a", "b")))
        edge = LensEdge((0, 0), (1, 0), ("a",))
        with pytest.raises(LensError, match="complete nerve"):
            NerveGraph(config, nodes, (edge,), trace_count=2, passed_count=2)

    def test_empty_nodes_with_traces_refused_at_min_support_1(self) -> None:
        with pytest.raises(LensError, match="min_support 1"):
            NerveGraph(
                LensConfig(), (), (), trace_count=5, passed_count=5
            )

    def test_structureless_side_is_unknown_not_pass(self) -> None:
        # min_support above every cluster: both graphs observe no
        # structure. That is no baseline, never a vacuous PASS.
        config = LensConfig(min_support=100)
        report = compare_graphs(
            build_graph(_healthy("ref"), config),
            build_graph(_healthy("cand"), config),
        )
        assert report.reference.nodes == ()
        assert report.candidate.nodes == ()
        assert report.verdict is Verdict.UNKNOWN
        assert not report.release_allowed

    def test_trace_in_two_turns_bands_refused(self) -> None:
        config = LensConfig()
        nodes = (LensNode(0, 0, ("a",)), LensNode(0, 1, ("a",)))
        edge = LensEdge((0, 0), (0, 1), ("a",))
        with pytest.raises(LensError, match="one turns band"):
            NerveGraph(config, nodes, (edge,), trace_count=1, passed_count=1)

    def test_trace_spanning_too_many_intervals_refused(self) -> None:
        config = LensConfig(overlap=0.0)
        nodes = (LensNode(0, 0, ("a",)), LensNode(2, 0, ("a",)))
        edge = LensEdge((0, 0), (2, 0), ("a",))
        with pytest.raises(LensError, match="no single lens value"):
            NerveGraph(config, nodes, (edge,), trace_count=1, passed_count=1)

    def test_lens_max_covered_for_every_declared_config(self) -> None:
        # Regression: float cover arithmetic made the last interval
        # end differ from lens_max for many valid configs and crashed
        # build_graph on a trace exactly at lens_max (for example
        # resolution=6, overlap=0.3, range [0, 12]).
        for resolution in range(1, 11):
            for overlap in (0.0, 0.1, 0.3, 0.5, 0.7, 0.75):
                for lens_min, lens_max in (
                    (0.0, 12.0),
                    (-3.0, 7.0),
                    (0.0, 1.0),
                    (0.1, 0.3),
                    (2.0, 14.0),
                ):
                    config = LensConfig(
                        retry_weight=lens_max,
                        error_weight=0.0,
                        lens_min=lens_min,
                        lens_max=lens_max,
                        resolution=resolution,
                        overlap=overlap,
                    )
                    at_max = (
                        TraceRecord(
                            "edge-0", retries=1, tool_errors=0, turns=3,
                            passed=True,
                        ),
                    )
                    graph = build_graph(at_max, config)
                    assert graph.node_keys == frozenset(
                        {(resolution - 1, 0)}
                    ), (resolution, overlap, lens_min, lens_max)

    def test_lens_min_covered_for_every_declared_config(self) -> None:
        for resolution in range(1, 11):
            for overlap in (0.0, 0.3, 0.5, 0.75):
                config = LensConfig(
                    retry_weight=2.0,
                    error_weight=0.0,
                    lens_min=2.0,
                    lens_max=14.0,
                    resolution=resolution,
                    overlap=overlap,
                )
                at_min = (
                    TraceRecord(
                        "edge-0", retries=1, tool_errors=0, turns=3,
                        passed=True,
                    ),
                )
                graph = build_graph(at_min, config)
                assert graph.node_keys == frozenset({(0, 0)})

    def test_top_level_exports_are_namespaced(self) -> None:
        import agenteval_bench as package

        for generic in (
            "build_graph",
            "compare_graphs",
            "lens_value",
            "naive_pass_rate",
            "TraceRecord",
            "NodeKey",
            "NerveGraph",
        ):
            assert not hasattr(package, generic), generic
        for namespaced in (
            "build_failure_mode_lens_graph",
            "compare_failure_mode_lens_graphs",
            "failure_mode_lens_value",
            "failure_mode_lens_naive_pass_rate",
            "FailureModeLensTraceRecord",
            "FailureModeLensNodeKey",
            "FailureModeLensNerveGraph",
            "audit_failure_mode_lens_case",
            "failure_mode_lens_case_from_json",
            "render_failure_mode_lens_summary",
        ):
            assert hasattr(package, namespaced), namespaced

    def test_shipped_example_case_is_exercised(self) -> None:
        example = (
            pathlib.Path(__file__).resolve().parent.parent
            / "examples"
            / "failure-mode-lens-case.json"
        )
        report = audit_case(case_from_json(example.read_text()))
        assert report.verdict is Verdict.FAIL
        assert report.novel_nodes != ()
        assert report.novel_edges != ()
        assert not report.release_allowed

    def test_truncated_candidate_is_unknown_not_pass(self) -> None:
        config = LensConfig()
        reference = build_graph(_healthy("ref"), config)
        truncated = build_graph(_healthy("cand")[:1], config)
        report = compare_graphs(reference, truncated)
        assert report.novel_nodes == ()
        assert report.verdict is Verdict.UNKNOWN
        assert not report.release_allowed

    def test_candidate_at_coverage_floor_can_pass(self) -> None:
        config = LensConfig()
        reference = build_graph(_healthy("ref"), config)
        at_floor = build_graph(_healthy("cand")[:9], config)
        report = compare_graphs(reference, at_floor)
        assert report.verdict is Verdict.PASS

    def test_singleton_interior_node_impossible_under_overlap(self) -> None:
        # Every value in interior interval 2 also sits in interval 1
        # or 3 at overlap 0.5, so a singleton interior node at
        # min_support 1 cannot be produced by the pipeline.
        with pytest.raises(LensError, match="no single lens value"):
            NerveGraph(
                LensConfig(),
                (LensNode(2, 0, ("a",)),),
                (),
                trace_count=1,
                passed_count=1,
            )

    def test_underflow_node_impossible_when_lens_min_not_positive(self) -> None:
        with pytest.raises(LensError, match="underflow cannot occur"):
            NerveGraph(
                LensConfig(),
                (LensNode(-1, 0, ("a",)),),
                (),
                trace_count=1,
                passed_count=1,
            )

    def test_trace_missing_from_retained_middle_node_refused(self) -> None:
        config = LensConfig(overlap=0.75)
        nodes = (
            LensNode(0, 0, ("a", "b")),
            LensNode(1, 0, ("b",)),
            LensNode(2, 0, ("a", "b")),
        )
        edges = (
            LensEdge((0, 0), (1, 0), ("b",)),
            LensEdge((0, 0), (2, 0), ("a", "b")),
            LensEdge((1, 0), (2, 0), ("b",)),
        )
        with pytest.raises(LensError, match="no single lens value"):
            NerveGraph(config, nodes, edges, trace_count=2, passed_count=2)

    def test_exact_lens_value_not_rounded_into_range(self) -> None:
        # Float 0.3 * 3 == 0.8999999999999999 == lens_max, but the
        # exact declared lens exceeds lens_max: overflow node, not
        # the last interval.
        config = LensConfig(
            retry_weight=0.3,
            error_weight=0.0,
            lens_min=0.0,
            lens_max=0.8999999999999999,
            resolution=1,
            overlap=0.0,
        )
        graph = build_graph(
            (TraceRecord("x", retries=3, tool_errors=0, turns=3,
                         passed=False),),
            config,
        )
        assert graph.node_keys == frozenset({(1, 0)})

    def test_extreme_counts_land_in_overflow_not_crash(self) -> None:
        graph = build_graph(
            (TraceRecord("x", retries=10**400, tool_errors=0, turns=3,
                         passed=False),)
        )
        assert graph.node_keys == frozenset({(LensConfig().resolution, 0)})

    def test_extreme_config_weight_refused_as_lens_error(self) -> None:
        with pytest.raises(LensError, match="too large"):
            LensConfig(retry_weight=10**400)

    def test_resolution_above_declared_bound_refused(self) -> None:
        with pytest.raises(LensError, match="resolution must be at most"):
            LensConfig(resolution=10**8)

    def test_padded_trace_id_refused(self) -> None:
        with pytest.raises(LensError, match="whitespace"):
            TraceRecord(" p", retries=0, tool_errors=0, turns=3, passed=True)

    def test_partial_config_json_refused(self) -> None:
        with pytest.raises(LensError, match="missing keys"):
            case_from_json(
                '{"config": {"resolution": 6, "overlap": 0.5},'
                ' "reference": [], "candidate": []}'
            )

    def test_case_duplicate_trace_ids_refused_at_construction(self) -> None:
        from agenteval_bench.failure_mode_lens import LensCase

        record = TraceRecord("dup-0", retries=0, tool_errors=0, turns=3,
                             passed=True)
        with pytest.raises(LensError, match="duplicate trace_id"):
            LensCase(
                config=LensConfig(),
                reference=(record, record),
                candidate=(),
            )


class TestJsonAuthoring:
    def _case_text(self) -> str:
        def record(item: TraceRecord) -> dict[str, object]:
            return {
                "trace_id": item.trace_id,
                "retries": item.retries,
                "tool_errors": item.tool_errors,
                "turns": item.turns,
                "passed": item.passed,
            }

        return json.dumps(
            {
                "config": LensConfig().to_dict(),
                "reference": [record(item) for item in _healthy("ref")],
                "candidate": [
                    record(item)
                    for item in _healthy("cand") + _poisoned("poison")
                ],
            }
        )

    def test_case_from_json_round_trip_fails_on_regime(self) -> None:
        report = audit_case(case_from_json(self._case_text()))
        assert report.verdict is Verdict.FAIL
        assert report.novel_edges != ()

    def test_unknown_key_refused(self) -> None:
        with pytest.raises(LensError, match="unknown keys"):
            case_from_json(
                '{"reference": [], "candidate": [], "surprise": 1}'
            )

    def test_duplicate_json_key_refused(self) -> None:
        with pytest.raises(LensError, match="duplicate JSON key"):
            case_from_json(
                '{"reference": [], "reference": [], "candidate": []}'
            )

    def test_non_finite_number_refused(self) -> None:
        with pytest.raises(LensError, match="non-finite"):
            case_from_json(
                '{"config": {"overlap": NaN},'
                ' "reference": [], "candidate": []}'
            )

    def test_bool_count_in_json_refused(self) -> None:
        with pytest.raises(LensError, match="must be an integer"):
            case_from_json(
                '{"reference": [{"trace_id": "t-0", "retries": true,'
                ' "tool_errors": 0, "turns": 3, "passed": true}],'
                ' "candidate": []}'
            )

    def test_missing_batch_refused(self) -> None:
        with pytest.raises(LensError, match="candidate is required"):
            case_from_json('{"reference": []}')
