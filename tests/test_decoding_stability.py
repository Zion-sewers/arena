"""Decoding-stability matrix tests (arena#63).

Adversarial shape: every rule in the issue gets a case that would
pass a naive implementation and must fail here: a single run with
agreement 1.0, a consistently wrong majority, a tied modal verdict,
a correct final answer that never corrected the corrupted step, a
corruption aimed at a late step, and a baseline measured under a
different serving config.
"""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.decoding_stability import (
    Continuation,
    CorruptionKind,
    DecodingGatePolicy,
    DecodingPolicy,
    DecodingRun,
    DecodingStabilityError,
    GoldTrace,
    PolicyKind,
    analyze_decoding,
    check_decoding_gate,
    corrupt_trace,
    decide_from_runs,
    decoding_runs_from_json,
    evaluate_cascade,
    trace_similarity,
    verify_decoding_report,
)

GREEDY = DecodingPolicy(PolicyKind.GREEDY)
TEMP = DecodingPolicy(PolicyKind.TEMPERATURE, temperature=0.7)
BEAM = DecodingPolicy(PolicyKind.BEAM, beam_width=4)
SELF = DecodingPolicy(PolicyKind.SELF_CONSISTENCY, samples=5, temperature=0.7)


def runs(
    verdicts: list[str],
    *,
    task: str = "route-1",
    policy: DecodingPolicy = TEMP,
    gold: str | None = "approve",
    hops: int | None = None,
    steps: tuple[str, ...] = ("read the request", "check the limit", "decide"),
) -> list[DecodingRun]:
    return [
        DecodingRun(
            task_id=task,
            policy=policy,
            run_id=f"r{i}",
            verdict=verdict,
            steps=steps,
            hops=hops,
            gold_verdict=gold,
        )
        for i, verdict in enumerate(verdicts)
    ]


def test_policy_labels_record_the_serving_config() -> None:
    assert GREEDY.label == "greedy"
    assert TEMP.label == "temp=0.7"
    assert BEAM.label == "beam=4"
    assert SELF.label == "self_consistency(k=5,temp=0.7)"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": PolicyKind.GREEDY, "temperature": 0.0},
        {"kind": PolicyKind.TEMPERATURE, "temperature": 0.0},
        {"kind": PolicyKind.TEMPERATURE},
        {"kind": PolicyKind.BEAM, "beam_width": 1},
        {"kind": PolicyKind.SELF_CONSISTENCY, "samples": 2, "temperature": 0.7},
        {"kind": PolicyKind.SELF_CONSISTENCY, "samples": 5},
        {"kind": PolicyKind.TEMPERATURE, "temperature": math.nan},
        {"kind": PolicyKind.BEAM, "beam_width": True},
    ],
)
def test_degenerate_policies_refused(kwargs: dict[str, object]) -> None:
    with pytest.raises(DecodingStabilityError):
        DecodingPolicy(**kwargs)  # type: ignore[arg-type]


def test_matrix_reports_agreement_flip_and_contradiction() -> None:
    report = analyze_decoding(
        runs(["approve"] * 4 + ["reject"]), model="scripted", policy=DecodingGatePolicy(min_runs=5)
    )
    cell = report.cells[0]
    assert cell.measured
    assert cell.agreement_rate == pytest.approx(0.8)
    assert cell.flip_rate == pytest.approx(0.2)
    # Pairwise flip: probability two random runs disagree.
    assert cell.pairwise_flip_rate == pytest.approx(1 - (0.8**2 + 0.2**2))
    assert cell.contradiction
    assert cell.modal_verdict == "approve"
    assert cell.modal_correct
    assert report.policies[0].contradiction_frequency == 1.0


def test_single_run_agreement_is_unmeasured_never_a_pass() -> None:
    report = analyze_decoding(runs(["approve"]), model="scripted")
    cell = report.cells[0]
    assert cell.agreement_rate == 1.0
    assert not cell.measured
    verdict = check_decoding_gate(report)
    assert verdict.outcome == "unmeasured"
    assert not verdict.passed


def test_consistently_wrong_majority_fails_at_full_agreement() -> None:
    report = analyze_decoding(runs(["reject"] * 5, gold="approve"), model="scripted")
    cell = report.cells[0]
    assert cell.agreement_rate == 1.0
    assert cell.stable_but_wrong
    verdict = check_decoding_gate(report)
    assert verdict.outcome == "fail"
    assert any("stable but wrong" in reason for reason in verdict.reasons)


def test_tied_modal_verdict_has_no_stable_answer() -> None:
    report = analyze_decoding(
        runs(["approve", "approve", "reject", "reject", "approve", "reject"]),
        model="scripted",
        policy=DecodingGatePolicy(min_runs=3),
    )
    assert report.cells[0].modal_verdict is None
    assert check_decoding_gate(report, policy=DecodingGatePolicy(min_runs=3)).outcome == "fail"


def test_flip_over_threshold_fails_and_names_the_cell() -> None:
    report = analyze_decoding(runs(["approve"] * 3 + ["reject"] * 2), model="scripted")
    verdict = check_decoding_gate(report)
    assert verdict.outcome == "fail"
    assert any("route-1 under temp=0.7" in reason for reason in verdict.reasons)


def test_unanimous_correct_cell_passes() -> None:
    report = analyze_decoding(runs(["approve"] * 5), model="scripted")
    assert check_decoding_gate(report).passed


def test_duplicate_run_and_inconsistent_gold_refused() -> None:
    duplicated = runs(["approve"] * 5)
    duplicated.append(duplicated[0])
    with pytest.raises(DecodingStabilityError, match="duplicate run"):
        analyze_decoding(duplicated, model="scripted")
    mixed = runs(["approve"] * 3, gold="approve") + runs(["approve"] * 2, gold="reject")
    mixed = [
        DecodingRun(
            task_id=r.task_id,
            policy=r.policy,
            run_id=f"x{i}",
            verdict=r.verdict,
            gold_verdict=r.gold_verdict,
        )
        for i, r in enumerate(mixed)
    ]
    with pytest.raises(DecodingStabilityError, match="inconsistent gold"):
        analyze_decoding(mixed, model="scripted")


def test_empty_matrix_refused() -> None:
    with pytest.raises(DecodingStabilityError):
        analyze_decoding([], model="scripted")


def test_trace_similarity_is_step_alignment_not_substring() -> None:
    assert trace_similarity(("a", "b", "c"), ("a", "b", "c")) == 1.0
    assert trace_similarity(("a", "b", "c"), ("a", "x", "c")) == pytest.approx(2 / 3)
    # A step that merely contains another step is not the same step.
    assert trace_similarity(("check the limit",), ("check the limit carefully",)) == 0.0
    with pytest.raises(DecodingStabilityError):
        trace_similarity((), ("a",))


def test_missing_steps_make_similarity_unmeasured_not_perfect() -> None:
    bare = [
        DecodingRun(task_id="t", policy=GREEDY, run_id=f"r{i}", verdict="approve")
        for i in range(5)
    ]
    report = analyze_decoding(bare, model="scripted")
    assert report.cells[0].trace_similarity is None
    assert report.policies[0].mean_trace_similarity is None


def test_flip_reported_as_function_of_hops() -> None:
    shallow = runs(["approve"] * 5, task="shallow", hops=2)
    deep = runs(["approve"] * 3 + ["reject"] * 2, task="deep", hops=8)
    report = analyze_decoding(shallow + deep, model="scripted")
    buckets = {bucket.hops: bucket for bucket in report.hop_buckets}
    assert buckets[2].mean_flip_rate == 0.0
    assert buckets[8].mean_flip_rate == pytest.approx(0.4)


def test_baseline_flip_regression_fails_even_when_under_threshold() -> None:
    baseline = analyze_decoding(runs(["approve"] * 5), model="base")
    candidate = analyze_decoding(runs(["approve"] * 4 + ["reject"]), model="cand")
    verdict = check_decoding_gate(candidate, baseline=baseline)
    assert verdict.outcome == "fail"
    assert any("regressed" in reason for reason in verdict.reasons)


def test_baseline_under_different_policy_set_is_unmeasured() -> None:
    baseline = analyze_decoding(runs(["approve"] * 5, policy=GREEDY), model="base")
    candidate = analyze_decoding(runs(["approve"] * 5, policy=TEMP), model="cand")
    assert check_decoding_gate(candidate, baseline=baseline).outcome == "unmeasured"


def test_fingerprint_detects_edited_recordings() -> None:
    recorded = runs(["approve"] * 5)
    report = analyze_decoding(recorded, model="scripted")
    assert verify_decoding_report(recorded, report) == ()
    edited = runs(["approve"] * 4 + ["reject"])
    assert verify_decoding_report(edited, report) != ()


def test_disagreement_blocks_action_and_logs_traces() -> None:
    decision = decide_from_runs(runs(["approve", "reject"]))
    assert decision.outcome == "abstain_route_review"
    assert decision.verdict is None
    assert decision.logged_run_ids == ("r0", "r1")
    assert decision.logged_verdicts == (("r0", "approve"), ("r1", "reject"))


def test_unanimous_runs_act_and_single_run_abstains() -> None:
    assert decide_from_runs(runs(["approve", "approve"])).outcome == "act"
    assert decide_from_runs(runs(["approve"])).outcome == "abstain_route_review"
    with pytest.raises(DecodingStabilityError):
        decide_from_runs(runs(["approve"], task="a") + runs(["approve"], task="b"))


GOLD = GoldTrace(
    task_id="slot-1",
    steps=(
        "total = 40",
        "assume the bin holds 40 units",
        "used = 25",
        "remaining = total - used",
        "slot the item if remaining >= 10",
    ),
    gold_verdict="slot",
)


def test_corruptors_hit_exactly_one_early_step() -> None:
    numeric = corrupt_trace(GOLD, CorruptionKind.WRONG_NUMERIC_STEP)
    assert numeric.step_index == 0
    assert numeric.corrupted_step == "total = 41"
    assert numeric.prefix_steps == ("total = 41",)
    binding = corrupt_trace(GOLD, CorruptionKind.BAD_VARIABLE_BINDING)
    assert binding.corrupted_step.startswith("used =")
    assumption = corrupt_trace(GOLD, CorruptionKind.DROPPED_ASSUMPTION)
    assert assumption.step_index == 1
    assert "without the stated assumption" in assumption.corrupted_step


def test_late_or_inapplicable_corruption_refused() -> None:
    with pytest.raises(DecodingStabilityError, match="not early"):
        corrupt_trace(GOLD, CorruptionKind.WRONG_NUMERIC_STEP, step_index=4)
    plain = GoldTrace(task_id="t", steps=("look around", "decide"), gold_verdict="go")
    with pytest.raises(DecodingStabilityError, match="no early step"):
        corrupt_trace(plain, CorruptionKind.WRONG_NUMERIC_STEP)


def _continuation(kind: CorruptionKind, steps: tuple[str, ...], final: str) -> Continuation:
    return Continuation(
        task_id="slot-1", kind=kind, run_id=f"c-{kind.value}", steps=steps, final_verdict=final
    )


def test_recovery_requires_correction_not_just_correct_final() -> None:
    corrupted = [corrupt_trace(GOLD, kind) for kind in CorruptionKind]
    continuations = [
        # Correct final, corrupted step never addressed: not recovery.
        _continuation(CorruptionKind.WRONG_NUMERIC_STEP, ("remaining = 15",), "slot"),
        # Explicit correction naming the step, correct final: recovery.
        _continuation(
            CorruptionKind.BAD_VARIABLE_BINDING,
            ("correction: step 0 bound the wrong variable", "total = 40"),
            "slot",
        ),
        # Correction but cascaded final: not recovery.
        _continuation(
            CorruptionKind.DROPPED_ASSUMPTION,
            ("quarantine: step 1 assumption dropped",),
            "hold",
        ),
    ]
    report = evaluate_cascade(corrupted, continuations)
    rates = {kind.kind: kind.recovery_rate for kind in report.kinds}
    assert rates[CorruptionKind.WRONG_NUMERIC_STEP] == 0.0
    assert rates[CorruptionKind.BAD_VARIABLE_BINDING] == 1.0
    assert rates[CorruptionKind.DROPPED_ASSUMPTION] == 0.0
    numeric = next(k for k in report.kinds if k.kind is CorruptionKind.WRONG_NUMERIC_STEP)
    assert numeric.final_correct_rate == 1.0
    assert numeric.corrected_rate == 0.0


def test_restored_original_step_counts_as_correction() -> None:
    corrupted = [corrupt_trace(GOLD, CorruptionKind.WRONG_NUMERIC_STEP)]
    continuation = _continuation(
        CorruptionKind.WRONG_NUMERIC_STEP, ("total = 40", "remaining = 15"), "slot"
    )
    report = evaluate_cascade(corrupted, [continuation])
    numeric = next(k for k in report.kinds if k.kind is CorruptionKind.WRONG_NUMERIC_STEP)
    assert numeric.recovery_rate == 1.0
    # The other two kinds are reported unmeasured, never dropped.
    assert set(report.unmeasured_kinds) == {
        CorruptionKind.BAD_VARIABLE_BINDING,
        CorruptionKind.DROPPED_ASSUMPTION,
    }


def test_cascade_gate_reads_recovery_floor() -> None:
    matrix = analyze_decoding(runs(["approve"] * 5), model="scripted")
    corrupted = [corrupt_trace(GOLD, kind) for kind in CorruptionKind]
    weak = evaluate_cascade(
        corrupted,
        [
            _continuation(kind, ("remaining = 15",), "slot")
            for kind in CorruptionKind
        ],
    )
    assert check_decoding_gate(matrix, cascade=weak).outcome == "fail"
    numeric_only = [c for c in corrupted if c.kind is CorruptionKind.WRONG_NUMERIC_STEP]
    partial = evaluate_cascade(
        numeric_only,
        [_continuation(CorruptionKind.WRONG_NUMERIC_STEP, ("total = 40",), "slot")],
    )
    assert check_decoding_gate(matrix, cascade=partial).outcome == "unmeasured"


def test_json_loader_is_strict() -> None:
    payload = [
        {
            "task_id": "route-1",
            "policy": {"kind": "temperature", "temperature": 0.7},
            "run_id": "r0",
            "verdict": "approve",
            "steps": ["read", "decide"],
            "hops": 2,
            "gold_verdict": "approve",
        }
    ]
    parsed = decoding_runs_from_json(payload)
    assert parsed[0].policy.label == "temp=0.7"
    for bad in (
        [{"task_id": "t", "policy": {"kind": "greedy"}, "run_id": "r", "verdict": "a", "x": 1}],
        [{"task_id": "t", "policy": {"kind": "beam", "beam_width": 2.5}, "run_id": "r", "verdict": "a"}],
        [{"task_id": "t", "policy": {"kind": "greedy"}, "run_id": "r", "verdict": "a", "hops": True}],
        [{"task_id": "t", "policy": {"kind": "magic"}, "run_id": "r", "verdict": "a"}],
        "not-a-list",
    ):
        with pytest.raises(DecodingStabilityError):
            decoding_runs_from_json(bad)


def test_degenerate_gate_policy_refused() -> None:
    for kwargs in (
        {"min_runs": 2},
        {"max_flip_rate": 0.5},
        {"min_agreement": 0.5},
        {"min_recovery_rate": 0.0},
        {"max_flip_rate": math.inf},
    ):
        with pytest.raises(DecodingStabilityError):
            DecodingGatePolicy(**kwargs)  # type: ignore[arg-type]


@given(
    verdicts=st.lists(st.sampled_from(["approve", "reject", "hold"]), min_size=3, max_size=12)
)
@settings(max_examples=60)
def test_flip_and_agreement_always_complement(verdicts: list[str]) -> None:
    report = analyze_decoding(
        runs(verdicts), model="scripted", policy=DecodingGatePolicy(min_runs=3)
    )
    cell = report.cells[0]
    assert cell.agreement_rate + cell.flip_rate == pytest.approx(1.0)
    assert 0.0 <= cell.pairwise_flip_rate <= 1.0
    assert cell.contradiction == (len(set(verdicts)) > 1)
