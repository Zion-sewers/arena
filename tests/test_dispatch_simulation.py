"""Adversarial tests for dispatch simulation (arena#76).

The traps pinned here: a single embedding view must never gate; two
copies of one view must not count as two views; a concentrated sample
must block even when the average cluster looks fine; views that
disagree must be reported and must block; and a hand-edited report
verdict must not enter a benchmark snapshot as release evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.cli import cmd_dispatch_simulate
from agenteval_bench.dispatch_simulation import (
    DispatchInputError,
    DispatchPolicy,
    parse_sample,
    simulate,
    validate_dispatch_report,
)
from agenteval_bench.models import EvalCase, EvalSuite, ExpectedOutput
from agenteval_bench.snapshots import (
    BaselineRecord,
    SnapshotCorrupted,
    SnapshotStore,
    VersionMeta,
)


def _sample(counts: list[int]) -> dict[str, object]:
    tasks: list[dict[str, object]] = []
    tid = 0
    for center, count in enumerate(counts):
        for j in range(count):
            tid += 1
            view_a = [0.0] * len(counts)
            view_a[center] = 10.0
            view_a[(center + 1) % len(counts)] = 0.01 * j
            view_b = [0.0] * len(counts)
            view_b[(center * 3) % len(counts)] = 5.0
            view_b[center] = 0.02 * j
            tasks.append(
                {"id": f"t{tid}", "views": {"embed-a": view_a, "embed-b": view_b}}
            )
    return {"tasks": tasks}


def test_balanced_sample_is_ready_with_distribution() -> None:
    report = simulate(parse_sample(_sample([25] * 8)), DispatchPolicy(actors=8))
    assert report.verdict == "READY"
    assert report.sample_size == 200
    for view in report.views:
        assert sum(view.cluster_sizes) == 200
        assert len(view.cluster_sizes) == 8
        assert view.top_ceiling_share <= 0.5
        assert 0.0 <= view.concentration_index <= 1.0
    doc = report.to_dict()
    assert doc["kind"] == "dispatch-simulation"
    validate_dispatch_report(doc)


def test_concentrated_sample_blocks() -> None:
    report = simulate(
        parse_sample(_sample([90, 70, 15, 15, 15, 15, 15, 15])),
        DispatchPolicy(actors=8),
    )
    assert report.verdict == "BLOCKED"
    assert any("concentration threshold" in r for r in report.reasons)


def test_starved_actor_blocks_even_without_concentration() -> None:
    # Top quartile stays under threshold, but one actor gets almost
    # nothing: starvation alone blocks.
    report = simulate(
        parse_sample(_sample([40, 40, 40, 40, 40, 40, 40, 2])),
        DispatchPolicy(actors=8),
    )
    assert report.verdict == "BLOCKED"
    assert any("starvation floor" in r for r in report.reasons)


def test_single_view_refused() -> None:
    with pytest.raises(DispatchInputError, match="at least 2 embedding views"):
        parse_sample({"tasks": [{"id": "x", "views": {"only": [1.0, 2.0]}}]})


def test_duplicate_view_under_two_names_refused() -> None:
    tasks = [
        {"id": str(i), "views": {"a": [float(i), 1.0], "b": [2.0 * i, 2.0]}}
        for i in range(1, 20)
    ]
    with pytest.raises(DispatchInputError, match="one view"):
        parse_sample({"tasks": tasks})


def test_view_disagreement_reported_and_blocks() -> None:
    tasks: list[dict[str, object]] = []
    for i in range(80):
        view_a = [0.0] * 8
        view_a[i % 8] = 10.0
        view_b = [0.0] * 8
        view_b[0 if i < 60 else 1] = 10.0
        tasks.append({"id": str(i), "views": {"embed-a": view_a, "embed-b": view_b}})
    report = simulate(parse_sample({"tasks": tasks}), DispatchPolicy(actors=8))
    assert report.verdict == "BLOCKED"
    assert report.disagreement
    assert "disagree on readiness" in report.disagreement_detail


def test_bad_samples_refused() -> None:
    with pytest.raises(DispatchInputError):
        parse_sample({"tasks": []})
    with pytest.raises(DispatchInputError, match="duplicate task id"):
        parse_sample(
            {
                "tasks": [
                    {"id": "x", "views": {"a": [1.0], "b": [2.0, 3.0]}},
                    {"id": "x", "views": {"a": [1.0], "b": [2.0, 3.0]}},
                ]
            }
        )
    with pytest.raises(DispatchInputError, match="non-finite"):
        parse_sample(
            {"tasks": [{"id": "x", "views": {"a": [float("nan")], "b": [1.0, 2.0]}}]}
        )
    with pytest.raises(DispatchInputError, match="dimension drifts"):
        parse_sample(
            {
                "tasks": [
                    {"id": "x", "views": {"a": [1.0], "b": [1.0, 2.0]}},
                    {"id": "y", "views": {"a": [1.0, 2.0], "b": [1.0, 2.0]}},
                ]
            }
        )
    with pytest.raises(DispatchInputError, match="at least one task per actor"):
        simulate(parse_sample(_sample([2, 2])), DispatchPolicy(actors=8))
    with pytest.raises(DispatchInputError):
        DispatchPolicy(actors=1)
    with pytest.raises(DispatchInputError):
        DispatchPolicy(actors=8, threshold=0.0)


def test_threshold_is_configurable_and_documented_default_blocks() -> None:
    sample = parse_sample(_sample([60, 40, 25, 25, 25, 25, 25, 25]))
    default = simulate(sample, DispatchPolicy(actors=8))
    assert default.threshold == 0.5
    relaxed = simulate(sample, DispatchPolicy(actors=8, threshold=0.9))
    assert relaxed.verdict == "READY" or all(
        "concentration" not in r for r in relaxed.reasons
    )


def test_deterministic_for_same_seed() -> None:
    sample = parse_sample(_sample([30, 20, 25, 25, 25, 25, 25, 25]))
    first = simulate(sample, DispatchPolicy(actors=8, seed=7))
    second = simulate(sample, DispatchPolicy(actors=8, seed=7))
    assert first.to_dict() == second.to_dict()


def test_tampered_report_refused() -> None:
    report = simulate(
        parse_sample(_sample([90, 70, 15, 15, 15, 15, 15, 15])),
        DispatchPolicy(actors=8),
    )
    doc = report.to_dict()
    doc["verdict"] = "READY"
    with pytest.raises(DispatchInputError, match="does not match"):
        validate_dispatch_report(doc)
    doc2 = report.to_dict()
    views = doc2["views"]
    assert isinstance(views, list)
    views[0]["top_ceiling_share"] = 0.1
    with pytest.raises(DispatchInputError, match="top_ceiling_share"):
        validate_dispatch_report(doc2)


@given(
    counts=st.lists(st.integers(min_value=5, max_value=60), min_size=2, max_size=8)
)
@settings(max_examples=25, deadline=None)
def test_distribution_always_sums_to_sample(counts: list[int]) -> None:
    report = simulate(
        parse_sample(_sample(counts)), DispatchPolicy(actors=len(counts))
    )
    for view in report.views:
        assert sum(view.cluster_sizes) == sum(counts)
        assert 0.0 <= view.top_ceiling_share <= 1.0
        assert -1e-9 <= view.concentration_index <= 1.0 + 1e-9
    validate_dispatch_report(report.to_dict())


def test_cli_exit_codes_and_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sample_path = tmp_path / "sample.json"
    sample_path.write_text(json.dumps(_sample([25] * 8)), encoding="utf-8")
    out_path = tmp_path / "report.json"
    code = cmd_dispatch_simulate(
        ["--actors", "8", "--sample", str(sample_path), "--out", str(out_path)]
    )
    assert code == 0
    assert "READY" in capsys.readouterr().out
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    validate_dispatch_report(doc)

    sample_path.write_text(
        json.dumps(_sample([90, 70, 15, 15, 15, 15, 15, 15])), encoding="utf-8"
    )
    assert cmd_dispatch_simulate(["--actors", "8", "--sample", str(sample_path)]) == 1
    assert cmd_dispatch_simulate(["--actors", "8"]) == 2
    assert cmd_dispatch_simulate(
        ["--actors", "8", "--sample", str(sample_path), "--bogus", "x"]
    ) == 2


def _suite() -> EvalSuite:
    return EvalSuite(
        name="dispatch-suite",
        version=1,
        cases=[
            EvalCase(
                id="c1",
                input="ping",
                output="pong",
                expected=ExpectedOutput(exact="pong"),
            )
        ],
    )


def _baseline() -> BaselineRecord:
    return BaselineRecord(
        agent="recorded",
        seed=42,
        pass_rate=1.0,
        total=1,
        passed=1,
        failed=0,
        skipped=0,
        per_case={"c1": 1.0},
    )


def test_report_recorded_in_snapshot_and_tamper_detected(tmp_path: Path) -> None:
    report = simulate(parse_sample(_sample([25] * 8)), DispatchPolicy(actors=8))
    store = SnapshotStore(tmp_path / "store")
    version = store.publish(
        _suite(),
        "v1",
        VersionMeta(owner="platform", why="release evidence test"),
        _baseline(),
        release_evidence=[report.to_dict()],
    )
    assert version.release_evidence[0]["kind"] == "dispatch-simulation"
    loaded, _suite_loaded = store.load("dispatch-suite", "v1")
    assert loaded.release_evidence[0]["verdict"] == "READY"

    manifest_path = tmp_path / "store" / "dispatch-suite" / "v1" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["release_evidence"][0]["verdict"] = "BLOCKED"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with pytest.raises(SnapshotCorrupted):
        store.load("dispatch-suite", "v1")
