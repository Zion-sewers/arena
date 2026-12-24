"""Adversarial tests for differential new-failure gating (arena#102)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from agenteval_bench.differential_gate import (
    BaselineKind,
    CaseOutcome,
    DifferentialCase,
    DifferentialGateError,
    DifferentialReport,
    DifferentialVerdict,
    Outcome,
    SuiteRun,
    case_from_json,
    evaluate_differential,
    render_gate_summary,
    require_pass,
    verify_differential_report,
)

DIGEST = hashlib.sha256(b"suite-v1").hexdigest()
IDS = tuple(f"F{i}" for i in range(1, 8))


def run(run_id, failures, digest=DIGEST, suite="suite", ids=IDS):
    return SuiteRun(
        run_id=run_id,
        suite_id=suite,
        suite_digest=digest,
        outcomes=tuple(
            CaseOutcome(c, Outcome.FAIL if c in failures else Outcome.PASS)
            for c in ids
        ),
    )


def case(base, cand, **over):
    kw = {
        "case_ids": IDS,
        "baseline_kind": BaselineKind.LIVE,
        "baseline": run("live-1", base),
        "candidate": run("cand-1", cand),
    }
    kw.update(over)
    return DifferentialCase(**kw)


BASE = {"F1", "F2", "F3", "F4", "F5"}


def test_one_new_failure_blocks_inside_naive_threshold():
    report = evaluate_differential(case(BASE, BASE | {"F6"}))
    assert report.verdict is DifferentialVerdict.BLOCK
    assert report.new_failures == ("F6",)
    assert report.culprit_set_size == 1
    assert len(report.candidate_failures) == 6  # context only


def test_fewer_but_all_known_passes_with_overlap():
    report = evaluate_differential(case(BASE, {"F1", "F3"}))
    assert report.verdict is DifferentialVerdict.PASS
    assert report.baseline_overlap == ("F1", "F3")
    assert report.fixed_failures == ("F2", "F4", "F5")
    assert require_pass(report) is report
    assert "baseline_overlap: F1, F3" in render_gate_summary(report)


def test_empty_delta_passes_regardless_of_baseline_size():
    report = evaluate_differential(case(BASE, set(BASE)))
    assert report.verdict is DifferentialVerdict.PASS
    assert report.culprit_set_size == 0
    report = evaluate_differential(case(BASE, set()))
    assert report.verdict is DifferentialVerdict.PASS


def test_absolute_count_never_gates():
    # Candidate fails everything the baseline fails, plus nothing:
    # a huge absolute count still passes; one new case still blocks
    # when the candidate total is smaller than the baseline total.
    assert evaluate_differential(case(BASE, set(BASE))).verdict is (
        DifferentialVerdict.PASS
    )
    report = evaluate_differential(case(BASE, {"F6"}))
    assert report.verdict is DifferentialVerdict.BLOCK
    assert report.new_failures == ("F6",)


@pytest.mark.parametrize(
    "over",
    [
        {"candidate": run("cand-1", set(), digest="0" * 64)},
        {"candidate": run("cand-1", set(), suite="other")},
        {"candidate": run("live-1", set())},
        {"candidate": run("cand-1", set(), ids=IDS[:-1])},
        {"baseline": run("live-1", BASE, ids=IDS[:-1])},
        {"candidate": run("cand-1", set(), ids=IDS + ("F8",))},
    ],
)
def test_identity_or_coverage_mismatch_is_unknown_not_pass(over):
    report = evaluate_differential(case(BASE, set(), **over))
    assert report.verdict is DifferentialVerdict.UNKNOWN
    assert report.culprit_set_size == 0
    assert report.new_failures == ()
    assert "n/a (UNKNOWN)" in render_gate_summary(report)
    with pytest.raises(DifferentialGateError):
        require_pass(report)


def test_forged_reports_do_not_verify():
    blocked = evaluate_differential(case(BASE, BASE | {"F6"}))
    for forged in (
        replace(blocked, verdict=DifferentialVerdict.PASS),
        replace(blocked, new_failures=(), culprit_set_size=0),
        replace(blocked, content_hash="0" * 64),
        DifferentialReport(
            verdict=DifferentialVerdict.PASS,
            suite_id="suite",
            suite_digest=DIGEST,
            baseline_run_id="live-1",
            candidate_run_id="cand-1",
            baseline_kind=BaselineKind.LIVE,
            new_failures=(),
            baseline_overlap=(),
            fixed_failures=(),
            baseline_failures=(),
            candidate_failures=(),
            culprit_set_size=0,
            reasons=("trust me",),
        ),
    ):
        with pytest.raises(DifferentialGateError):
            verify_differential_report(forged)
        with pytest.raises(DifferentialGateError):
            require_pass(forged)


def test_subclassed_report_does_not_verify():
    class Forged(DifferentialReport):
        pass

    report = evaluate_differential(case(BASE, {"F1"}))
    fields = {k: v for k, v in report.__dict__.items() if k != "_seal"}
    forged = Forged(**fields)
    with pytest.raises(DifferentialGateError):
        verify_differential_report(forged)


def test_exact_types_and_duplicates_refused():
    class S(str):
        pass

    with pytest.raises(DifferentialGateError):
        CaseOutcome(S("F1"), Outcome.PASS)
    with pytest.raises(DifferentialGateError):
        CaseOutcome("F1", "pass")  # type: ignore[arg-type]
    with pytest.raises(DifferentialGateError):
        SuiteRun(
            run_id="r",
            suite_id="suite",
            suite_digest=DIGEST,
            outcomes=(
                CaseOutcome("F1", Outcome.PASS),
                CaseOutcome("F1", Outcome.FAIL),
            ),
        )
    with pytest.raises(DifferentialGateError):
        case(BASE, set(), case_ids=IDS + ("F1",))
    with pytest.raises(DifferentialGateError):
        case(BASE, set(), case_ids=())
    with pytest.raises(DifferentialGateError):
        case(BASE, set(), baseline_kind="live")  # type: ignore[arg-type]


def _json_case(**over):
    def r(rid, fails):
        return {
            "run_id": rid,
            "suite_id": "suite",
            "suite_digest": DIGEST,
            "outcomes": {
                c: ("fail" if c in fails else "pass") for c in IDS
            },
        }

    data = {
        "case_ids": list(IDS),
        "baseline_kind": "replay_of_live",
        "baseline": r("live-1", BASE),
        "candidate": r("cand-1", {"F1"}),
    }
    data.update(over)
    return json.dumps(data)


def test_json_round_trip_and_caller_verdict_refused():
    report = case_from_json(_json_case()).run()
    assert report.verdict is DifferentialVerdict.PASS
    assert report.to_dict()["culprit_set_size"] == 0
    # A caller-supplied decision or count is an unknown key: refused,
    # never read.
    for extra in ({"verdict": "PASS"}, {"culprit_set_size": 0},
                  {"new_failures": []}):
        with pytest.raises(DifferentialGateError):
            case_from_json(_json_case(**extra))


def test_json_strictness():
    with pytest.raises(DifferentialGateError):
        case_from_json('{"case_ids": [], "case_ids": []}')
    with pytest.raises(DifferentialGateError):
        case_from_json(_json_case(baseline_kind="stale_snapshot"))
    bad = json.loads(_json_case())
    bad["candidate"]["outcomes"]["F1"] = "passed"
    with pytest.raises(DifferentialGateError):
        case_from_json(json.dumps(bad))
    bad = json.loads(_json_case())
    bad["candidate"]["outcomes"]["F1"] = True
    with pytest.raises(DifferentialGateError):
        case_from_json(json.dumps(bad))
    with pytest.raises(DifferentialGateError):
        case_from_json("NaN")
    with pytest.raises(DifferentialGateError):
        case_from_json("x" * 4_000_001)


def test_render_truncation_is_marked():
    ids = tuple(f"C{i:02d}" for i in range(30))
    report = evaluate_differential(
        DifferentialCase(
            case_ids=ids,
            baseline_kind=BaselineKind.LIVE,
            baseline=run("live-1", set(), ids=ids),
            candidate=run("cand-1", set(ids), ids=ids),
        )
    )
    assert report.culprit_set_size == 30
    assert "+10 more" in render_gate_summary(report)
    assert len(report.to_dict()["new_failures"]) == 30


def test_consistent_mutation_with_recomputed_hash_fails():
    # Erasing the new failure everywhere and recomputing a plain
    # sha256 over the mutated fields must not verify: the seal is
    # an HMAC under a module-private key, and replace() does not
    # carry the mint token.
    blocked = evaluate_differential(case(BASE, BASE | {"F6"}))
    forged = replace(
        blocked,
        verdict=DifferentialVerdict.PASS,
        new_failures=(),
        culprit_set_size=0,
        candidate_failures=tuple(sorted(BASE)),
        baseline_overlap=tuple(sorted(BASE)),
        content_hash=hashlib.sha256(b"forged").hexdigest(),
    )
    with pytest.raises(DifferentialGateError):
        require_pass(forged)
    # In-place mutation of a genuine PASS into different content
    # also breaks the seal.
    genuine = evaluate_differential(case(BASE, {"F1"}))
    object.__setattr__(genuine, "candidate_run_id", "other-run")
    with pytest.raises(DifferentialGateError):
        verify_differential_report(genuine)
