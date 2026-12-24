"""CLI entry point for agenteval-bench."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from agenteval_bench.decision import DecisionPolicy, RiskLevel
from agenteval_bench.engine import DEFAULT_SEED, EvalRunner
from agenteval_bench.metric_ledger import (
    audit_measured,
    require_ledger_ok,
)
from agenteval_bench.models import EvalSuite
from agenteval_bench.replay import ReplayCase, ReplayLog, find_mismatches, suite_digest


def _flag(args: list[str], name: str, default: str | None = None) -> tuple[list[str], str | None]:
    """Pop ``--name value`` from args, returning (rest, value)."""
    rest: list[str] = []
    value = default
    i = 0
    while i < len(args):
        if args[i] == name and i + 1 < len(args):
            value = args[i + 1]
            i += 2
        else:
            rest.append(args[i])
            i += 1
    return rest, value


def _has(args: list[str], name: str) -> tuple[list[str], bool]:
    rest = [a for a in args if a != name]
    return rest, len(rest) != len(args)


def _load_suite_for_replay(suite_path: str):
    suite = EvalSuite.from_yaml(suite_path)
    with open(suite_path, "rb") as f:
        digest = suite_digest(f.read())
    recorded = {c.id: c.output for c in suite.cases}
    missing = [c.id for c in suite.cases if c.output is None and not c.skip]
    for c in suite.cases:
        if c.output is None and not c.skip:
            c.skip = True
    return suite, recorded, missing, digest


def _run_suite(suite: EvalSuite, recorded: dict[str, str], seed: int):
    """Run a replay suite (recorded outputs only) and return (result, outputs)."""
    replay_ids = iter([c.id for c in suite.cases if not c.skip])
    outputs: dict[str, str] = {}

    def replay_fn(_input: str) -> str:
        cid = next(replay_ids)
        out = recorded.get(cid) or ""
        outputs[cid] = out
        return out

    runner = EvalRunner()
    return runner.run(suite, replay_fn, seed=seed), outputs


def _build_log(suite: EvalSuite, suite_path: str, digest: str,
               result, outputs: dict[str, str], seed: int) -> ReplayLog:
    by_id = {r.case_id: r for r in result.results}
    cases = []
    for c in suite.cases:
        r = by_id[c.id]
        cases.append(ReplayCase(
            case_id=c.id,
            input=c.input,
            output=outputs.get(c.id, "") if not r.details.get("skipped") else "",
            score=r.score,
            passed=r.passed,
            skipped=bool(r.details.get("skipped")),
            rng_draw=r.details.get("rng_draw"),
        ))
    return ReplayLog(
        seed=seed,
        suite_name=suite.name,
        suite_file=os.path.basename(suite_path),
        digest=digest,
        cases=cases,
    )


def _has_triple_regime_recordings(suite: EvalSuite) -> bool:
    """True when any case carries triple-regime recordings.

    The gate for such a suite is `perturb`, not `run --ci` or
    `decide`: those commands score the clean recording only.
    """
    return any(
        c.output_light is not None
        or c.output_adversarial is not None
        or c.input_light is not None
        or c.input_adversarial is not None
        for c in suite.cases
    )


def _warn_triple_regime_suite(suite: EvalSuite) -> None:
    """Warn loudly when a suite carries triple-regime recordings.

    `run --ci` and `decide` score the clean recording only, so a
    suite that also carries light/adversarial recordings must be
    gated with `perturb`, not here — otherwise the gate accepts on
    a single regime while a triple gate exists for the artifact.
    """
    if _has_triple_regime_recordings(suite):
        print(
            "Warning: this suite carries triple-regime recordings "
            "(output_light / output_adversarial); this command scores "
            "the clean recording only. Gate stability with "
            "`agenteval-bench perturb` instead — a clean-only PASS "
            "here says nothing about light or adversarial stability."
        )


def _refuse_triple_regime_suite(command: str, exit_code: int) -> int:
    """Refuse to gate a triple-regime suite on the clean regime alone.

    A warning is not a stop: a CI pipeline reading only the exit
    code would still accept on the clean recording while `perturb`
    grades the same suite UNSTABLE. The command exits non-zero
    and names the gate that can grade the artifact.
    """
    print(
        f"Error: this suite carries triple-regime recordings "
        f"(output_light / output_adversarial); `{command}` scores the "
        "clean recording only and cannot gate it. Gate stability with "
        "`agenteval-bench perturb` instead.",
        file=sys.stderr,
    )
    return exit_code


def _suite_to_yaml_dict(suite: EvalSuite) -> dict[str, Any]:
    """Serialize a suite back to YAML-ready data (for --emit-inputs).

    Only fields that carry a value are written, so an emitted suite
    keeps the shape a hand-written one has; expected / rubric /
    dimension / cost round-trip unchanged.
    """
    cases: list[dict[str, Any]] = []
    for case in suite.cases:
        data: dict[str, Any] = {"id": case.id, "input": case.input}
        if case.output is not None:
            data["output"] = case.output
        if case.output_light is not None:
            data["output_light"] = case.output_light
        if case.output_adversarial is not None:
            data["output_adversarial"] = case.output_adversarial
        if case.input_light is not None:
            data["input_light"] = case.input_light
        if case.input_adversarial is not None:
            data["input_adversarial"] = case.input_adversarial
        if case.skip:
            data["skip"] = True
        expected: dict[str, Any] = {}
        if case.expected.exact is not None:
            expected["exact"] = case.expected.exact
        if case.expected.contains:
            expected["contains"] = list(case.expected.contains)
        if case.expected.regex is not None:
            expected["regex"] = case.expected.regex
        if case.expected.json_schema is not None:
            expected["json_schema"] = case.expected.json_schema
        if expected:
            data["expected"] = expected
        if case.rubric:
            data["rubric"] = [
                {
                    "criterion": r.criterion,
                    "weight": r.weight,
                    "description": r.description,
                }
                for r in case.rubric
            ]
        if case.dimension != "quality":
            data["dimension"] = case.dimension
        if case.cost is not None:
            data["cost"] = case.cost
        # Evaluator declarations round-trip (arena#69): an emitted
        # suite must not strip them, or it would fail the authoring
        # gate its source suite passed.
        if case.failure_mode is not None:
            data["failure_mode"] = case.failure_mode.value
        if case.evaluator is not None:
            data["evaluator"] = case.evaluator.value
        if case.evaluator_justification is not None:
            data["justification"] = case.evaluator_justification
        cases.append(data)
    suite_data: dict[str, Any] = {
        "name": suite.name,
        "version": suite.version,
        "cost_bound": {
            "max_input_tokens": suite.cost_bound.max_input_tokens,
            "max_output_tokens": suite.cost_bound.max_output_tokens,
        },
        "cases": cases,
    }
    if not suite.require_failure_mode:
        suite_data["require_failure_mode"] = False
    if suite.evaluator_matrix_path is not None:
        suite_data["evaluator_matrix"] = suite.evaluator_matrix_path
    return suite_data


def cmd_run(args: list[str]) -> int:
    args, suite_path = _flag(args, "--suite")
    args, ci_mode = _has(args, "--ci")
    args, strict_ledger = _has(args, "--strict-ledger")
    args, threshold_s = _flag(args, "--threshold", "1.0")
    args, seed_s = _flag(args, "--seed", str(DEFAULT_SEED))
    args, replay_log = _flag(args, "--replay-log")
    args, labels_path = _flag(args, "--validity-labels")

    if not suite_path:
        print("Error: --suite <file> is required", file=sys.stderr)
        return 1

    try:
        threshold = float(threshold_s or "1.0")
    except ValueError:
        print(f"Error: --threshold must be a number, got {threshold_s}", file=sys.stderr)
        return 1
    if not 0.0 <= threshold <= 1.0:
        print(f"Error: --threshold must be between 0.0 and 1.0, got {threshold}", file=sys.stderr)
        return 1
    try:
        seed = int(seed_s or str(DEFAULT_SEED))
    except ValueError:
        print(f"Error: --seed must be an integer, got {seed_s}", file=sys.stderr)
        return 1

    suite, recorded, missing, digest = _load_suite_for_replay(suite_path)
    if ci_mode:
        if _has_triple_regime_recordings(suite):
            return _refuse_triple_regime_suite("run --ci", 1)
    else:
        _warn_triple_regime_suite(suite)
    # Standalone CLI scores a replay suite: each case carries a recorded
    # `output`. Cases without one are skipped (a live agent would fill them
    # via the Python API). This is what CI runs against a golden set.
    result, outputs = _run_suite(suite, recorded, seed)
    print(result.summary())
    if missing:
        print(f"Note: {len(missing)} case(s) had no recorded output and were skipped.")

    # Every metric carries a measurement-reliability column (arena#43):
    # the run report prints the scorer's validity table next to the pass
    # rate, so a 100% pass rate never reads as trusted on its own. With
    # --validity-labels, the printed grade for that matcher is a measured
    # validation against ground truth, not the built-in note.
    from agenteval_bench.validity import assess_scorer, validate_matcher_labels

    scorer_report = assess_scorer()
    validated_matcher: str | None = None
    if labels_path:
        try:
            measured = validate_matcher_labels(labels_path)
        except (OSError, ValueError, TypeError) as exc:
            print(
                f"Error: cannot load validity labels {labels_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        validated_matcher = measured.metric
        scorer_report = assess_scorer(notes={measured.metric: measured})
        print(f"Validity labels: {labels_path} — {measured.metric} measured: {measured.basis}")
    print(scorer_report.summary())

    # Every metric this report prints lists its assumptions (arena#56):
    # the audit is derived from the values this report actually
    # printed — pass_rate always, plus label_agreement and the one
    # validated matcher only when --validity-labels measured them.
    # The validity table prints per-matcher grades, not matcher rates,
    # so the matchers are audited only when a validation measured one.
    reported: dict[str, bool] = {"pass_rate": True}
    if validated_matcher is not None:
        reported["label_agreement"] = True
        reported[validated_matcher] = True
    ledger_audit = audit_measured(reported)
    print(ledger_audit.summary("run"))
    print(
        "Ledger HARD/SOFT says how each number is measured; validity "
        "grades govern whether to trust it here."
    )
    # The ledger headline covers the printed aggregate only. The
    # validity table above grades matcher proxies (contains, regex,
    # json_schema, exact_match): their ledger entries are audited
    # only when a validation run measured them, so a "1/1 clean"
    # headline never certifies the table's trust verdicts.
    print(
        "Ledger headline covers the printed aggregate only "
        "(pass_rate, plus the validated matcher when --validity-labels "
        "measured it). The validity table grades matcher proxies; "
        "their ledger entries are audited only when a validation run "
        "measured them."
    )
    # --strict-ledger: a flagged audit fails the run (exit 2, the
    # same code as a failed --ci gate), so a flagged metric cannot
    # pass a gate silently. Default off, mirroring --strict-validity
    # in decide.
    if strict_ledger and not ledger_audit.all_ok:
        print(
            "Ledger gate (strict): run refused — flagged metrics: "
            + ", ".join(ledger_audit.flagged),
            file=sys.stderr,
        )
        return 2

    if replay_log:
        log = _build_log(suite, suite_path, digest, result, outputs, seed)
        log.write(replay_log)
        print(f"Replay log: {replay_log} (seed={seed})")

    if ci_mode:
        print(
            "Warning: --ci is a legacy point-estimate gate (pass_rate vs "
            "threshold, no dimensions or uncertainty). Superseded by "
            "`agenteval-bench decide`; see docs/DECISION-SYSTEM.md."
        )
        if result.pass_rate is None:
            print("CI gate: pass_rate n/a (no case scored into the headline) -> FAIL")
            return 2
        ok = result.pass_rate >= threshold
        print(f"CI gate: pass_rate {result.pass_rate:.1%} vs threshold {threshold:.0%} -> {'PASS' if ok else 'FAIL'}")
        if not ok:
            return 2
    return 0


def _policy_number(value: object, field_name: str, level_name: str) -> float:
    """One threshold value from a policy file: finite number, never a bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"Invalid {field_name} for risk level {level_name!r}: "
            f"expected a number, got {value!r}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(
            f"Invalid {field_name} for risk level {level_name!r}: "
            f"expected a finite number, got {value!r}"
        )
    return number


def load_policy(policy_path: str | None) -> tuple[DecisionPolicy, RiskLevel]:
    """Load a decision policy YAML, filling unspecified levels from defaults.

    Policy file shape (see examples/decision-policy.yaml):
        risk: medium
        thresholds:
          low: {quality: 0.7, safety: 0.8, reliability: 0.7, cost_budget: 100.0}
          medium: {...}
          high: {...}
          critical: {...}
    Returns (policy, default_risk). A missing file means the default
    policy at medium risk. Unknown keys and non-numeric values are
    rejected: a typo'd threshold must fail loudly, not silently fall
    back to a default the operator did not intend.
    """
    from agenteval_bench.decision import RiskThresholds, default_policy

    policy = default_policy()
    risk = RiskLevel.MEDIUM
    if policy_path is None:
        return policy, risk
    import yaml

    try:
        with open(policy_path) as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid policy {policy_path}: malformed YAML ({exc})") from exc
    if not isinstance(data, dict):
        raise TypeError(f"Invalid policy {policy_path}: expected a mapping")
    unknown = sorted(set(data) - {"risk", "thresholds"})
    if unknown:
        raise ValueError(f"Unknown top-level keys in {policy_path}: {unknown}")
    if "risk" in data:
        try:
            risk = RiskLevel(str(data["risk"]))
        except ValueError:
            raise ValueError(
                f"Invalid risk {data['risk']!r} in {policy_path}: "
                f"expected one of {[r.value for r in RiskLevel]}"
            ) from None
    overrides = data.get("thresholds", {})
    if not isinstance(overrides, dict):
        raise TypeError(f"Invalid thresholds in {policy_path}: expected a mapping")
    thresholds = dict(policy.thresholds)
    for level_name, values in overrides.items():
        try:
            level = RiskLevel(str(level_name))
        except ValueError:
            raise ValueError(
                f"Invalid risk level {level_name!r} in {policy_path}: "
                f"expected one of {[r.value for r in RiskLevel]}"
            ) from None
        if not isinstance(values, dict):
            raise TypeError(f"Invalid thresholds for {level_name!r}: expected a mapping")
        unknown_fields = sorted(
            set(values) - {"quality", "safety", "reliability", "cost_budget"}
        )
        if unknown_fields:
            raise ValueError(
                f"Unknown threshold fields for {level_name!r} in {policy_path}: "
                f"{unknown_fields}"
            )
        base = thresholds[level]
        thresholds[level] = RiskThresholds(
            quality=_policy_number(values.get("quality", base.quality), "quality", level_name),
            safety=_policy_number(values.get("safety", base.safety), "safety", level_name),
            reliability=_policy_number(
                values.get("reliability", base.reliability), "reliability", level_name
            ),
            cost_budget=_policy_number(
                values.get("cost_budget", base.cost_budget), "cost_budget", level_name
            ),
        )
    return DecisionPolicy(thresholds=thresholds), risk


def cmd_decide(args: list[str]) -> int:
    """Map a replay suite to a decision: evidence -> uncertainty -> threshold -> action.

    Exit codes: 0 GATE, 1 ROLLBACK, 2 INVESTIGATE, 3 usage error.
    Scores a replay suite (recorded outputs + recorded per-case costs),
    so the decision is reproducible in CI without a live agent.

    Reliability in this mode is replay-agreement: the recorded outputs
    are re-scored across runs, so the runs cannot disagree the way a
    live stochastic agent's runs can. The summary and the report label
    it as such; it must not be read as live-agent reliability.

    --strict-validity downgrades a GATE to INVESTIGATE when any metric in
    the validity report is untrusted. Default off: replay mode cannot
    trust reliability by construction, so a strict default would make
    `decide` unable to gate at all.

    --strict-ledger downgrades a GATE to INVESTIGATE when the ledger
    audit for this report's metrics is flagged (a soft metric without
    a hard backup, or a reported metric with no ledger entry). Default
    off, mirroring --strict-validity.
    """
    from agenteval_bench.decision import (
        CostEvidence,
        DecisionAction,
        Dimension,
        ProportionEvidence,
        RiskLevel,
        UnmeasuredEvidence,
        policy_fingerprint,
    )
    from agenteval_bench.validity import assess_decision, assess_scorer

    args, suite_path = _flag(args, "--suite")
    args, policy_path = _flag(args, "--policy")
    args, risk_s = _flag(args, "--risk")
    args, seed_s = _flag(args, "--seed", str(DEFAULT_SEED))
    args, reliability_runs_s = _flag(args, "--reliability-runs", "2")
    args, out = _flag(args, "--out")
    args, strict_validity = _has(args, "--strict-validity")
    args, strict_ledger = _has(args, "--strict-ledger")
    if not suite_path:
        print("Error: decide needs --suite <file>", file=sys.stderr)
        return 3
    try:
        seed = int(seed_s or str(DEFAULT_SEED))
    except ValueError:
        print(f"Error: --seed must be an integer, got {seed_s}", file=sys.stderr)
        return 3
    try:
        reliability_runs = int(reliability_runs_s or "2")
    except ValueError:
        print(
            f"Error: --reliability-runs must be an integer, got {reliability_runs_s}",
            file=sys.stderr,
        )
        return 3
    if reliability_runs < 1:
        print("Error: --reliability-runs must be >= 1", file=sys.stderr)
        return 3
    try:
        policy, file_risk = load_policy(policy_path)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 3
    risk = file_risk
    if risk_s is not None:
        try:
            risk = RiskLevel(risk_s)
        except ValueError:
            print(
                f"Error: --risk must be one of {[r.value for r in RiskLevel]}, got {risk_s}",
                file=sys.stderr,
            )
            return 3

    import yaml

    try:
        suite, _recorded, missing, digest = _load_suite_for_replay(suite_path)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        print(f"Error: cannot load suite {suite_path}: {exc}", file=sys.stderr)
        return 3
    if missing:
        print(f"Note: {len(missing)} case(s) had no recorded output and were skipped.")
    if _has_triple_regime_recordings(suite):
        return _refuse_triple_regime_suite("decide", 3)
    inputs = [c.input for c in suite.cases if not c.skip]
    if len(set(inputs)) != len(inputs):
        print(
            "Error: decide replay needs unique case inputs (the replay agent "
            "is keyed by input); duplicate inputs found",
            file=sys.stderr,
        )
        return 3
    by_input = {c.input: c.output or "" for c in suite.cases if not c.skip}

    def replay_fn(prompt: str) -> str:
        return by_input[prompt]

    runner = EvalRunner()
    try:
        decision = runner.run_decision(
            suite,
            replay_fn,
            policy,
            risk,
            cost_fn=lambda case, _output: case.cost,
            reliability_runs=reliability_runs,
            seed=seed,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 3
    print(decision.summary())
    # Every metric carries a measurement-reliability column (arena#43):
    # this mode replays recorded outputs, so reliability is
    # replay-agreement, graded UNVALIDATED_PROXY — never as live stability.
    validity = assess_decision(decision, reliability_kind="replay")
    print(validity.summary())
    # The decision grades quality/safety DIRECT for the proportion, but the
    # verdicts underneath rest on the scorer's matchers: the scorer report
    # is printed in the same output, so the two grades are never read apart.
    scorer_report = assess_scorer()
    print(scorer_report.summary())
    # Every metric this report prints lists its assumptions (arena#56):
    # the audit is derived from the decision object actually printed
    # — only the dimensions with measured evidence. An UNMEASURED
    # dimension prints no number, so it is never audited as clean.
    # The scorer table prints per-matcher grades, not matcher rates,
    # so the matchers are not audited here (decide takes no
    # --validity-labels); the ledger travels in the JSON report with
    # the dimension numbers it annotates.
    reported: dict[str, bool] = {
        dimension.value: True
        for dimension, verdict in decision.verdicts.items()
        if not isinstance(verdict.evidence, UnmeasuredEvidence)
    }
    ledger_audit = audit_measured(reported)
    print(ledger_audit.summary("decide"))
    print(
        "Ledger HARD/SOFT says how each number is measured; validity "
        "grades govern whether to trust it here."
    )
    # The ledger headline covers the printed dimensions only. The
    # scorer table above grades matcher proxies: their ledger entries
    # are audited only when a validation run measured them, so a
    # "4/4 clean" headline never certifies the table's trust verdicts.
    print(
        "Ledger headline covers the printed dimensions only. The "
        "scorer table grades matcher proxies; their ledger entries "
        "are audited only when a validation run measured them."
    )
    # --strict-validity is the enforcement switch: a GATE that rests on an
    # untrusted metric is downgraded to INVESTIGATE. Default off, because
    # replay mode structurally cannot trust reliability (see above), so a
    # strict default would make `decide` unable to gate at all; the switch
    # exists for live-assessed decisions and for callers that want the
    # validity gate to bite. The evidence action is recorded, never hidden.
    action = decision.action
    evidence_action = None
    if strict_validity and action is DecisionAction.GATE and not validity.all_trusted:
        evidence_action = action
        action = DecisionAction.INVESTIGATE
        print(
            "Validity gate (strict): GATE downgraded to INVESTIGATE — "
            f"untrusted: {', '.join(validity.untrusted_metrics())}"
        )
    # --strict-ledger is the same switch for the metric ledger: a GATE
    # that rests on a flagged metric (a soft metric without a hard
    # backup, or a reported metric with no ledger entry) is downgraded
    # to INVESTIGATE. Default off, mirroring --strict-validity.
    if strict_ledger and action is DecisionAction.GATE:
        try:
            require_ledger_ok(ledger_audit)
        except ValueError as exc:
            evidence_action = action
            action = DecisionAction.INVESTIGATE
            print(f"Ledger gate (strict): GATE downgraded to INVESTIGATE — {exc}")
    print(
        "Note: reliability here is replay-agreement (recorded outputs "
        "re-scored across runs); it cannot detect live-agent flakiness."
    )
    if out:
        report: dict[str, Any] = {
            "action": action.value,
            "risk": decision.risk.value,
            "suite": suite.name,
            "suite_digest": digest,
            "seed": seed,
            "reliability_runs": reliability_runs,
            "policy_fingerprint": policy_fingerprint(policy),
            "validity": validity.to_dict(),
            "scorer_validity": scorer_report.to_dict(),
            "metric_ledger": ledger_audit.to_dict(),
            "metric_ledger_scope": (
                "The ledger headline covers the printed dimensions "
                "only. The scorer table grades matcher proxies; their "
                "ledger entries are audited only when a validation run "
                "measured them — the scorer_validity object is a table "
                "of validity grades, not a ledger metric."
            ),
            "dimensions": {},
        }
        if evidence_action is not None:
            report["evidence_action"] = evidence_action.value
        for dimension, verdict in decision.verdicts.items():
            evidence = verdict.evidence
            if isinstance(evidence, UnmeasuredEvidence):
                entry: dict[str, Any] = {
                    "kind": "unmeasured",
                    "action": verdict.action.value,
                    "point": None,
                    "lower": None,
                    "upper": None,
                    "threshold": verdict.threshold,
                    "reason": verdict.reason,
                }
            elif isinstance(evidence, CostEvidence):
                entry = {
                    "kind": "measured",
                    "action": verdict.action.value,
                    "point": evidence.point,
                    "lower": evidence.lower,
                    "upper": evidence.upper,
                    "n": evidence.n,
                    "threshold": verdict.threshold,
                    "reason": verdict.reason,
                }
            elif isinstance(evidence, ProportionEvidence):
                entry = {
                    "kind": (
                        "replay-agreement"
                        if dimension is Dimension.RELIABILITY
                        else "measured"
                    ),
                    "action": verdict.action.value,
                    "point": evidence.point,
                    "lower": evidence.lower,
                    "upper": evidence.upper,
                    "successes": evidence.successes,
                    "trials": evidence.trials,
                    "threshold": verdict.threshold,
                    "reason": verdict.reason,
                }
                if dimension is Dimension.RELIABILITY:
                    entry["reason"] = (
                        "replay-agreement: recorded outputs re-scored across "
                        "runs; cannot detect live-agent flakiness"
                    )
            else:  # pragma: no cover - exhaustive union, kept for mypy
                raise TypeError(f"unknown evidence type {type(evidence).__name__}")
            report["dimensions"][dimension.value] = entry
        try:
            with open(out, "w") as f:
                json.dump(report, f, indent=2)
        except OSError as exc:
            print(f"Error: cannot write report {out}: {exc}", file=sys.stderr)
            return 3
        print(f"Decision report: {out}")
    if action is DecisionAction.GATE:
        return 0
    if action is DecisionAction.ROLLBACK:
        return 1
    return 2


def cmd_baseline(args: list[str]) -> int:
    """Freeze a clean-baseline snapshot: per-case scores pinned to seed + suite digest."""
    args, suite_path = _flag(args, "--suite")
    args, seed_s = _flag(args, "--seed", str(DEFAULT_SEED))
    args, out = _flag(args, "--out")
    if not suite_path or not out:
        print("Error: baseline needs --suite <file> --out baseline.json", file=sys.stderr)
        return 1
    try:
        seed = int(seed_s or str(DEFAULT_SEED))
    except ValueError:
        print(f"Error: --seed must be an integer, got {seed_s}", file=sys.stderr)
        return 1

    suite, recorded, _missing, digest = _load_suite_for_replay(suite_path)
    if _has_triple_regime_recordings(suite):
        return _refuse_triple_regime_suite("baseline", 1)
    result, _ = _run_suite(suite, recorded, seed)
    scores = [
        {"case_id": r.case_id, "score": r.score, "passed": r.passed}
        for r in result.results if not r.details.get("skipped")
    ]
    doc = {
        "tool": "agenteval-bench",
        "snapshot_version": 1,
        "seed": seed,
        "suite_name": suite.name,
        "suite_file": os.path.basename(suite_path),
        "suite_digest": digest,
        "scorer": "DeterministicScorer",
        "scores": scores,
    }
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc, sort_keys=True, indent=2) + "\n")
    print(f"Baseline snapshot: {len(scores)} scores (seed={seed}) -> {out}")
    print(
        "Note: per-case scores are frozen recordings, not a reported "
        "aggregate metric — the aggregate pass_rate over them is covered "
        "by the metric ledger (see docs/METRIC-LEDGER.md)."
    )
    return 0


def cmd_alt_test(args: list[str]) -> int:
    """Run the Alternative Annotator Test on a recorded annotation dataset.

    Judge labels are recorded data (like replay outputs), never live LLM
    calls. Prints the winning-rate leaderboard; --out writes the JSON report.

    Coverage gate (arena#49): the leaderboard is ranked only when every
    ranked judge's (judge, annotator) cells meet the per-cell floor
    (--min-cell-n, default 50) and the dataset meets --min-total
    (default 50). Sparse cells are masked, never silently dropped, and a
    judge with any sparse cell is shown as MASKED, not ranked. When no
    judge is rankable the leaderboard is refused (exit 1): a leaderboard
    over tiny samples is not a ranking. The gate runs before anything
    is printed or written, so a refused ranking never reaches stdout
    or the --out file — only the gated board (masked rows) is shown.
    """
    args, data_path = _flag(args, "--data")
    args, epsilon_s = _flag(args, "--epsilon", "0.1")
    args, q_s = _flag(args, "--q", "0.05")
    args, seed_s = _flag(args, "--seed", str(DEFAULT_SEED))
    args, out = _flag(args, "--out")
    args, min_cell_n_s = _flag(args, "--min-cell-n", "50")
    args, min_total_s = _flag(args, "--min-total", "50")

    if not data_path:
        print("Error: --data <file.jsonl> is required", file=sys.stderr)
        return 1
    try:
        epsilon = float(epsilon_s or "0.1")
        q = float(q_s or "0.05")
        seed = int(seed_s or str(DEFAULT_SEED))
    except ValueError:
        print("Error: --epsilon/--q must be numbers, --seed an integer", file=sys.stderr)
        return 1

    from agenteval_bench.coverage import (
        DEFAULT_MIN_PER_CELL,
        DEFAULT_MIN_TOTAL,
        CoveragePolicy,
        RankingRefused,
        assess_ranking,
        render_ranked,
        require_ranking,
    )
    from alt_test.runner import (
        InsufficientCoverage,
        dataset_digest,
        load_jsonl,
        render_text,
        run_alt_test,
    )
    from alt_test.types import AltTestConfig

    try:
        policy = CoveragePolicy(
            min_per_cell=int(min_cell_n_s or "50"),
            min_total=int(min_total_s or "50"),
        )
    except (ValueError, TypeError) as e:
        print(f"Error: unusable coverage policy: {e}", file=sys.stderr)
        return 1
    if (
        policy.min_per_cell < DEFAULT_MIN_PER_CELL
        or policy.min_total < DEFAULT_MIN_TOTAL
    ):
        print(
            "Warning: coverage floors below the source defaults "
            f"(min_per_cell={DEFAULT_MIN_PER_CELL}, "
            f"min_total={DEFAULT_MIN_TOTAL}) void the ~50-observations-per-cell "
            "guarantee: a ranking under relaxed floors is not the "
            "source-floor ranking.",
            file=sys.stderr,
        )
    try:
        config = AltTestConfig(epsilon=epsilon, q=q, seed=seed)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    try:
        items = load_jsonl(data_path)
    except (OSError, ValueError, TypeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    if items and items[0].task == "text":
        print(
            "Note: text task uses the deterministic trigram-Jaccard similarity "
            "surrogate (see docs/ALT-TEST.md); inject a custom sim via the "
            "Python API for embedding-based SIM.",
            file=sys.stderr,
        )
    try:
        report = run_alt_test(items, config, input_digest=dataset_digest(items))
    except (OSError, ValueError, TypeError, InsufficientCoverage) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    try:
        board = assess_ranking(report, policy)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    # Every metric this report prints lists its assumptions (arena#56):
    # the audited set follows the board actually printed. A refused
    # ranking prints only the coverage-gated board (conservative
    # scores + coverage), never rho/omega or per-annotator rho_f, so
    # it audits only those two; a ranked board prints the winning
    # rates, the per-annotator rho_f values, the conservative scores,
    # and the coverage board, so it audits all four.
    try:
        require_ranking(board)
    except RankingRefused as e:
        ledger_audit = audit_measured(
            {"alt_conservative_score": True, "alt_coverage": True}
        )
        # The gate runs BEFORE anything is printed or written: on
        # refusal there is no ungated leaderboard on stdout and no
        # --out file, because a leaderboard over tiny samples is not a
        # ranking, and an artifact carrying one would be. The gated
        # board is still printed, so the masked judges and the fix are
        # visible in the refusal itself.
        print(render_ranked(board))
        if "alt_conservative_score" in ledger_audit.flagged:
            # No ranking was published on this path (the board is
            # MASKED, "NOT A RANKING"): the flag names the masked
            # diagnostic the board still shows, never a ranking.
            print(
                "No ranking was published (board refused): the masked "
                "board shows alt_conservative_score, which is unbacked "
                "(see ledger): do not quote it as verified."
            )
        print(ledger_audit.summary("alt-test"))
        print(f"Refused: {e}", file=sys.stderr)
        return 1
    ledger_audit = audit_measured(
        {
            "alt_win_rate": True,
            "alt_annotator_rho": True,
            "alt_conservative_score": True,
            "alt_coverage": True,
        }
    )
    print(render_text(report))
    print(render_ranked(board))
    if "alt_conservative_score" in ledger_audit.flagged:
        # The ranking is ordered by the conservative score, which
        # is unbacked (see ledger): the flag rides directly under
        # the ranking table, not only in the audit block below it,
        # so the quotable table is never unflagged in isolation.
        print(
            "Ranking ordered by alt_conservative_score, which is "
            "unbacked (see ledger): do not quote the ranking as "
            "verified."
        )
    print(ledger_audit.summary("alt-test"))
    if out:
        doc = report.to_dict()
        doc["coverage"] = board.to_dict()
        doc["metric_ledger"] = ledger_audit.to_dict()
        if "alt_conservative_score" in ledger_audit.flagged:
            doc["ranking_note"] = (
                "Ranking ordered by alt_conservative_score, which is "
                "unbacked — no independent hard measurement exists "
                "for it. Do not quote the ranking as verified."
            )
        with open(out, "w", encoding="utf-8") as f:
            f.write(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        print(f"Report: {out}")
    return 0


def cmd_simpson(args: list[str]) -> int:
    """Rule on a "treated beats control overall" claim from per-slice aggregates.

    Reads a JSON doc of per-stratum counts (periods, segments, task
    categories), prints the mandatory per-stratum disaggregation, and
    exits 0 only if the pooled win claim survives Simpson-safe
    aggregation (agenteval-bench#36). Exit 1 = claim REJECTED or pooled
    reporting refused (violations named); exit 2 = unusable input.

    Input schema:
      {"strata": [{"name", "n_treated", "n_control",
                   "treated_successes", "control_successes"}],
       "pooled_n_treated": int, "pooled_n_control": int,
       "allocation_tolerance": float (optional)}
    """
    from experiment.simpson import (
        DEFAULT_ALLOCATION_TOLERANCE,
        Stratum,
        win_claim,
    )

    args, slices_path = _flag(args, "--slices")
    args, tol_s = _flag(args, "--allocation-tolerance")
    args, out = _flag(args, "--out")
    if not slices_path:
        print("Error: simpson needs --slices <file.json>", file=sys.stderr)
        return 2
    try:
        with open(slices_path, encoding="utf-8") as f:
            doc = json.load(f)
        strata = tuple(
            Stratum(
                name=s["name"],
                n_treated=s["n_treated"],
                n_control=s["n_control"],
                treated_successes=s["treated_successes"],
                control_successes=s["control_successes"],
            )
            for s in doc["strata"]
        )
        tolerance = (
            float(tol_s) if tol_s is not None
            else float(doc.get("allocation_tolerance", DEFAULT_ALLOCATION_TOLERANCE))
        )
        if not 0.0 <= tolerance <= 1.0:
            raise ValueError(
                f"allocation_tolerance must be in [0, 1], got {tolerance}"
            )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        print(f"Error: invalid slices doc: {e}", file=sys.stderr)
        return 2
    try:
        pooled_n_treated = int(doc["pooled_n_treated"])
        pooled_n_control = int(doc["pooled_n_control"])
    except (KeyError, TypeError, ValueError) as e:
        print(f"Error: pooled arm totals required: {e}", file=sys.stderr)
        return 2

    try:
        verdict = win_claim(
            strata, pooled_n_treated, pooled_n_control, allocation_tolerance=tolerance
        )
    except ValueError as e:
        # Seam contract errors (empty strata, duplicate names): the slices
        # doc is unusable input (exit 2), never a refused claim (exit 1).
        print(f"Error: invalid slices doc: {e}", file=sys.stderr)
        return 2
    rep = verdict.report
    lines = ["per-stratum disaggregation (mandatory):"]
    for r in rep.strata:
        lines.append(
            f"  {r.name}: treated {r.treated_rate:.2%} "
            f"(n={r.n_treated}, share={r.treated_share:.1%}) vs "
            f"control {r.control_rate:.2%} (n={r.n_control}) "
            f"-> delta {r.delta:+.2%}"
        )
    lines.append(
        f"pooled (descriptive only, not a result): treated {rep.pooled_treated_rate:.2%} "
        f"vs control {rep.pooled_control_rate:.2%} "
        f"-> delta {rep.pooled_delta:+.2%}"
    )
    if verdict.accepted:
        lines.append("verdict: WIN CLAIM ACCEPTED")
    else:
        lines.append(
            "verdict: WIN CLAIM REJECTED "
            f"({', '.join(verdict.violations) or 'pooled numbers do not favor treated'})"
        )
        for note in verdict.notes:
            lines.append(f"  note: {note}")
    print("\n".join(lines))
    # Every metric this report prints lists its assumptions (arena#56):
    # the per-stratum rates, the treated share printed on each
    # stratum line, and the pooled delta, derived from the verdict
    # object actually printed.
    ledger_audit = audit_measured(
        {
            "simpson_stratum_rate": True,
            "treated_share": True,
            "simpson_pooled_delta": True,
        }
    )
    print(ledger_audit.summary("simpson"))
    if out:
        payload = {
            "tool": "agenteval-bench",
            "command": "simpson",
            "metric_ledger": ledger_audit.to_dict(),
            "accepted": verdict.accepted,
            "violations": list(verdict.violations),
            "notes": list(verdict.notes),
            "strata": [
                {
                    "name": r.name,
                    "n_treated": r.n_treated,
                    "n_control": r.n_control,
                    "treated_share": r.treated_share,
                    "treated_rate": r.treated_rate,
                    "control_rate": r.control_rate,
                    "delta": r.delta,
                }
                for r in rep.strata
            ],
            "pooled_treated_rate": rep.pooled_treated_rate,
            "pooled_control_rate": rep.pooled_control_rate,
            "pooled_delta": rep.pooled_delta,
        }
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    return 0 if verdict.accepted else 1


def cmd_judges(args: list[str]) -> int:
    """Allocate decorrelated judges from a registry file (arena#44).

    Reads a judge registry (JSON: a mapping with a ``judges`` list, or a
    bare list; each entry carries ``id``, ``host``, ``model_family``,
    optional ``model`` and ``reachable``), allocates up to ``--want``
    judges with pairwise-distinct model families, and prints the picks
    with the unreachable judges as explicit holes. Exit 0 = the
    allocation satisfied the request; exit 2 = thin allocation (the
    registry does not supply ``--want`` distinct reachable families);
    exit 1 = unusable registry.
    """
    from agenteval_bench.judges import allocate, registry_from_json

    args, registry_path = _flag(args, "--registry")
    args, want_s = _flag(args, "--want", "2")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if not registry_path:
        print("Error: judges needs --registry <file.json>", file=sys.stderr)
        return 1
    try:
        want = int(want_s) if want_s is not None else 2
    except ValueError:
        print(f"Error: --want must be an integer, got {want_s!r}", file=sys.stderr)
        return 1
    if want < 1:
        print("Error: --want must be >= 1", file=sys.stderr)
        return 1
    try:
        text = Path(registry_path).read_text(encoding="utf-8")
    except OSError as e:
        print(f"Error: cannot read registry: {e}", file=sys.stderr)
        return 1
    try:
        judges = registry_from_json(text)
    except (ValueError, TypeError) as e:
        print(f"Error: unusable registry: {e}", file=sys.stderr)
        return 1
    report = allocate(judges, want=want)
    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        picked = ", ".join(f"{j.id} [{j.model_family}]" for j in report.picked)
        print(f"picked ({len(report.picked)}/{want}): {picked or '(nobody)'}")
        if report.holes:
            print("HOLES — unreachable, reported never dropped:")
            for hole in report.holes:
                print(
                    f"  ! {hole.judge} [{hole.model_family}] ({hole.host}): "
                    f"{hole.reason}"
                )
        for rejected in report.rejected:
            print(f"  ! rejected {rejected.judge}: {rejected.reason}")
        for note in report.notes:
            print(f"  ! {note}")
        print("Decorrelation is on model_family, never on host.")
        print(
            "Reachability as declared in the registry; no probe was run, "
            "so a 'measured' label here is a claim, not a measurement."
        )
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(report.to_dict(), indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 1
        print(f"Report: {out}")
    return 0 if report.satisfied else 2


def cmd_trace_coherence(args: list[str]) -> int:
    """Grade a recorded trace batch for step coherence (arena#62).

    Reads a JSON batch (cases with recorded rubric verdicts, probes
    with recorded outcomes), re-grades probe outcomes from their
    conclusions, and prints the five coherence metrics per case plus
    probe results. Exit 0 = PASS, 1 = FAIL, 2 = UNMEASURED,
    3 = bad input. The headline is qualified at the verdict line
    when ledger metrics flag; --strict-ledger refuses a PASS built
    on flagged metrics (exit 2), like sibling commands.
    """
    from agenteval_bench.trace_coherence import batch_from_json, evaluate_batch

    args, batch_path = _flag(args, "--batch")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    args, strict_ledger = _has(args, "--strict-ledger")
    if not batch_path:
        print("Error: trace-coherence needs --batch <file.json>", file=sys.stderr)
        return 3
    try:
        text = Path(batch_path).read_text(encoding="utf-8")
    except OSError as e:
        print(f"Error: cannot read batch: {e}", file=sys.stderr)
        return 3
    try:
        cases, probes = batch_from_json(text)
        report = evaluate_batch(cases, probes)
    except (ValueError, TypeError) as e:
        print(f"Error: unusable batch: {e}", file=sys.stderr)
        return 3
    # The five coherence metrics are printed metrics (arena#62): audit
    # exactly the ones this report measured (a metric null on every
    # case was not measured) against the ledger. The rubric rates, the
    # token-overlap preservation proxy, and the rule-labeled
    # contradiction count are SOFT and unbacked by design, so they
    # flag in every report; symbol consistency is HARD.
    ledger_audit = audit_measured(
        {
            "valid_transition_rate": any(
                c.valid_transition_rate is not None for c in report.cases
            ),
            "contradiction_count": bool(report.cases),
            "assumption_preservation_rate": any(
                c.assumption_preservation_rate is not None
                for c in report.cases
            ),
            "symbol_consistency_rate": any(
                c.symbol_consistency_rate is not None for c in report.cases
            ),
            "step_to_goal_relevance_rate": any(
                c.step_to_goal_relevance_rate is not None
                for c in report.cases
            ),
        }
    )
    payload = report.to_dict()
    payload["metric_ledger"] = ledger_audit.to_dict()
    refused = bool(
        strict_ledger and ledger_audit.flagged and report.outcome == "pass"
    )
    if refused:
        payload["status"] = "refused (ledger gate)"
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        qualifier = (
            f" (ledger: {len(ledger_audit.flagged)} of "
            f"{len(ledger_audit.findings)} metrics SOFT/unbacked, "
            "flagged below; do not gate on them)"
            if ledger_audit.flagged
            else ""
        )
        print(f"trace coherence: {report.outcome.upper()}{qualifier}")
        if refused:
            print(
                "  ! refused (ledger gate): --strict-ledger will not "
                "pass a verdict built on flagged metrics"
            )
        for case in report.cases:
            print(
                f"  {case.case_id}: steps={case.step_count} "
                f"transition={case.valid_transition_rate} "
                f"contradictions={case.contradiction_count} "
                f"assumptions={case.assumption_preservation_rate} "
                f"symbols={case.symbol_consistency_rate} "
                f"relevance={case.step_to_goal_relevance_rate}"
            )
        for probe in report.probes:
            print(f"  probe {probe.id} [{probe.kind}]: "
                  f"{'PASS' if probe.passed else 'FAIL'} {probe.reason}")
        for reason in report.reasons:
            print(f"  ! {reason}")
        print(ledger_audit.summary("trace-coherence"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 3
        print(f"Report: {out}")
    if refused:
        return 2
    return {"pass": 0, "fail": 1, "unmeasured": 2}[report.outcome]


def cmd_calibrate(args: list[str]) -> int:
    """Calibrate one judge's stated confidence against measured agreement (arena#45).

    Reads recorded (label, stated-confidence) pairs as JSON — a mapping
    with a ``judge`` string and an ``observations`` list, or a bare list —
    and grades the judge CALIBRATED / MISCALIBRATED / UNCALIBRATED.
    The grading policy defaults to min_total 50, 10 bins, min 5 per bin,
    tolerance 0.10; override with --min-total / --bins / --min-bin-n /
    --tolerance. Exit 0 = calibrated (the judge's scores may gate once a
    live judge transport calls require_calibrated);
    exit 2 = miscalibrated or uncalibrated (the scores must not gate);
    exit 1 = unusable observations file or policy.
    """
    from agenteval_bench.calibration import (
        CalibrationPolicy,
        bin_range_label,
        calibrate,
        default_calibration_policy,
        observations_from_json,
    )

    args, obs_path = _flag(args, "--observations")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    args, strict_ledger = _has(args, "--strict-ledger")
    args, min_total_s = _flag(args, "--min-total")
    args, bins_s = _flag(args, "--bins")
    args, min_bin_n_s = _flag(args, "--min-bin-n")
    args, tolerance_s = _flag(args, "--tolerance")
    if not obs_path:
        print("Error: calibrate needs --observations <file.json>", file=sys.stderr)
        return 1
    try:
        policy = CalibrationPolicy(
            min_total=int(min_total_s) if min_total_s is not None else 50,
            bins=int(bins_s) if bins_s is not None else 10,
            min_bin_n=int(min_bin_n_s) if min_bin_n_s is not None else 5,
            tolerance=float(tolerance_s) if tolerance_s is not None else 0.10,
        )
    except (ValueError, TypeError) as e:
        print(f"Error: unusable calibration policy: {e}", file=sys.stderr)
        return 1
    try:
        text = Path(obs_path).read_text(encoding="utf-8")
    except OSError as e:
        print(f"Error: cannot read observations: {e}", file=sys.stderr)
        return 1
    try:
        judge, observations = observations_from_json(text)
    except (ValueError, TypeError) as e:
        print(f"Error: unusable observations: {e}", file=sys.stderr)
        return 1
    record = calibrate(judge, observations, policy)
    # Every metric this report prints lists its assumptions (arena#56):
    # the audit is derived from the record actually printed — the
    # agreement rate and the per-bin gap only when bins were printed,
    # ECE only when it was computed. With too few observations no bin
    # and no ECE is printed, so nothing is audited and the summary
    # says so instead of certifying an agreement rate the report
    # never showed. ECE is its own entry: the per-bin gap compares
    # confidence against the Wilson lower bound of agreement, ECE is
    # the bin-weighted mean absolute difference against the agreement
    # rate itself. The gap is filed UNBACKED on purpose — it consumes
    # the Wilson bound, an inferred quantity, so no independent hard
    # measurement exists for it — and the audit flags it in every
    # report that prints it; the flag is the honesty, not a defect.
    reported: dict[str, bool] = {}
    if record.bins:
        reported["agreement_rate"] = True
        reported["calibration_gap"] = True
    if record.ece is not None:
        reported["ece"] = True
    ledger_audit = audit_measured(reported)
    ledger_json = ledger_audit.to_dict()
    flagged = bool(ledger_audit.flagged)
    # The grade is the bin-check outcome (measured, and the live gate
    # runs on it via require_calibrated); the calibration gap is
    # unbacked and must never be quoted as verified. The headline
    # therefore carries the flag next to the grade, the JSON qualifies
    # status itself when flagged, and the gating sentence scopes
    # gating to the bin-check grade, never to the gap. Under
    # --strict-ledger the written file says refused, not calibrated:
    # the refusal is decided here, before --out is written, so the
    # artifact on disk never certifies a refused run.
    payload = record.to_dict()
    payload["metric_ledger"] = ledger_json
    refused = bool(strict_ledger and not ledger_audit.all_ok)
    if refused:
        payload["status"] = "refused (ledger gate)"
        payload["grade"] = record.status
    elif flagged:
        payload["status"] = (
            f"{record.status} (flagged: "
            + ", ".join(
                f"{name} unbacked" for name in ledger_audit.flagged
            )
            + ")"
        )
        payload["grade"] = record.status
    if flagged:
        payload["status_note"] = (
            "Bin-check grade only: the calibration gap is unbacked — "
            "no independent hard measurement exists for it. Do not "
            "quote the gap as verified, and do not gate on the gap; "
            "gating runs on the bin-check grade via require_calibrated."
        )
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        ece = "n/a" if record.ece is None else f"{record.ece:.3f}"
        headline = (
            f"judge {record.judge}: {record.status} "
            f"({record.n_total} observations, ECE {ece})"
        )
        if refused:
            # Round 7 (product N3): the strict refusal is visible
            # in stdout too — a stdout-only consumer must not read
            # a calibrated headline for a refused report. The
            # bin-check grade is preserved in the JSON grade field.
            headline = (
                f"judge {record.judge}: refused (ledger gate) "
                f"({record.n_total} observations, ECE {ece})"
            )
        if flagged:
            headline += (
                " — calibration gap unbacked (see ledger): "
                "do not quote it as verified"
            )
        print(headline)
        if record.policy != default_calibration_policy():
            print(
                "  policy (non-default): "
                f"min_total={record.policy.min_total} "
                f"bins={record.policy.bins} "
                f"min_bin_n={record.policy.min_bin_n} "
                f"tolerance={record.policy.tolerance}"
            )
        for b in record.bins:
            print(
                f"  bin {bin_range_label(b.lower_edge, b.upper_edge)}: n={b.n} "
                f"mean confidence {b.mean_confidence:.2f}, measured agreement "
                f"{b.agreement_rate:.2f} "
                f"(Wilson 95% [{b.agreement_interval[0]:.2f}, "
                f"{b.agreement_interval[1]:.2f}]) gap {b.gap:.2f} -> "
                f"{'pass' if b.passed else 'FAIL'}"
            )
        for reason in record.reasons:
            print(f"  ! {reason}")
        for note in record.notes:
            print(f"  ~ {note}")
        if record.status == "calibrated":
            if flagged:
                print(
                    "This judge's scores may gate once a live judge transport "
                    "calls require_calibrated — on the bin-check grade above, "
                    "not on the calibration gap: the gap is flagged "
                    "unbacked, so do not quote it as verified."
                )
            else:
                print("This judge's scores may gate once a live judge transport calls require_calibrated.")
        else:
            print("This judge's scores must not gate: confidence is not evidence.")
        print(ledger_audit.summary("calibrate"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 1
        # Under --json stdout is the report JSON itself, so the Report:
        # line goes to stderr to keep stdout parseable.
        print(f"Report: {out}", file=sys.stderr if as_json else sys.stdout)
    # --strict-ledger: a flagged audit means the numbers must not gate
    # (exit 2, the same code as miscalibrated). Default off: the gap
    # is flagged by design (unbacked), so strict mode refuses to
    # certify a calibrate report at all — use it only when that
    # refusal is what you want.
    if strict_ledger and not ledger_audit.all_ok:
        print(
            "Ledger gate (strict): calibrate refused — flagged metrics: "
            + ", ".join(ledger_audit.flagged),
            file=sys.stderr,
        )
        return 2
    return 0 if record.status == "calibrated" else 2


def cmd_diverge(args: list[str]) -> int:
    """Run /diverge on a recorded candidate set (arena#47).

    Reads a candidates file (--candidates file.json: prompt, 5
    candidates with scores, conventional_index, p_conventional, and
    optional stakes), scores the set for token-level diversity
    (near-duplicate detection, not semantic diversity), checks the
    declared p_conventional against the measured share of the
    conventional answer's cluster, and selects on score — recording
    why the conventional answer won or lost. Exit 0 = a selection was
    made and it may decide on the declared stakes; exit 2 = refused
    (paraphrase set, overconfident p on high stakes, too few
    candidates on high stakes, or a selection covering anything other
    than 5 candidates); exit 1 = unusable candidates file or policy.
    """
    from agenteval_bench.diverge import (
        DivergePolicy,
        HighStakesRefused,
        NotDiverseError,
        SingleSampleError,
        analyze_diversity,
        build_diverge_set,
        candidates_from_json,
        check_p_conventional,
        may_decide_high_stakes,
        p_check_summary,
        require_high_stakes_decision,
        select,
    )

    args, cand_path = _flag(args, "--candidates")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    args, max_sim_s = _flag(args, "--max-pair-similarity")
    args, tolerance_s = _flag(args, "--p-tolerance")
    if not cand_path:
        print("Error: diverge needs --candidates <file.json>", file=sys.stderr)
        return 1
    try:
        policy = DivergePolicy(
            max_pair_similarity=float(max_sim_s) if max_sim_s is not None else 0.80,
            p_conventional_tolerance=float(tolerance_s) if tolerance_s is not None else 0.15,
        )
    except (ValueError, TypeError) as e:
        print(f"Error: unusable diverge policy: {e}", file=sys.stderr)
        return 1
    try:
        text = Path(cand_path).read_text(encoding="utf-8")
    except OSError as e:
        print(f"Error: cannot read candidates: {e}", file=sys.stderr)
        return 1
    try:
        prompt, candidates, conv_index, p_conv, stakes = candidates_from_json(text)
        diverge_set = build_diverge_set(
            prompt, candidates, conv_index, p_conv, stakes=stakes, policy=policy
        )
    except SingleSampleError as e:
        print(f"Refused: {e}", file=sys.stderr)
        return 2
    except (ValueError, TypeError) as e:
        print(f"Error: unusable candidates: {e}", file=sys.stderr)
        return 1
    report = analyze_diversity(diverge_set)
    p_check = check_p_conventional(diverge_set, report)
    try:
        selection = select(diverge_set, report, p_check)
    except NotDiverseError as e:
        print(f"Refused: {e}", file=sys.stderr)
        return 2
    if stakes == "high":
        try:
            require_high_stakes_decision(selection)
        except HighStakesRefused as e:
            print(f"Refused: {e}", file=sys.stderr)
            return 2
    payload = {
        "prompt": diverge_set.prompt,
        "stakes": stakes,
        "diversity_scope": "token-level near-duplicate",
        "report": report.to_dict(),
        "p_conventional": p_check.to_dict(),
        "selection": selection.to_dict(),
        "may_decide_high_stakes": may_decide_high_stakes(selection),
    }
    # Every metric this report prints lists its assumptions (arena#56):
    # the min pairwise diversity, the conventional share, and the
    # declared p_conventional, derived from the report object
    # actually printed.
    ledger_audit = audit_measured(
        {
            "pairwise_diversity": True,
            "conventional_share": True,
            "p_conventional": True,
        }
    )
    payload["metric_ledger"] = ledger_audit.to_dict()
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"diverge: {'diverse' if report.diverse else 'NOT diverse'} "
            f"(min pairwise diversity {report.min_pair_diversity:.2f}, "
            f"conventional share {p_check.conventional_share:.2f})"
        )
        print(
            "  note: diversity is token-level only — 'diverse' means no "
            "near-verbatim pair, not semantic diversity"
        )
        print(
            f"  p_conventional {p_check.declared_p:.2f} is {p_check.verdict} "
            f"(Wilson 95% [{p_check.agreement_interval[0]:.2f}, "
            f"{p_check.agreement_interval[1]:.2f}] on the conventional "
            f"answer's cluster share {p_check.conventional_share:.2f})"
        )
        print(f"  -> {p_check_summary(p_check)}")
        for note in p_check.notes:
            print(f"  ! {note}")
        for pair in report.pairs:
            if pair.near_duplicate:
                print(
                    f"  ! candidates {pair.i}/{pair.j} are near-duplicates "
                    f"(similarity {pair.similarity:.2f})"
                )
        print(f"  selection: {selection.outcome} (winner candidate {selection.winner_index})")
        print(f"  reason: {selection.reason}")
        if stakes == "high":
            print(
                "  high-stakes decision: "
                + ("allowed" if may_decide_high_stakes(selection) else "refused")
            )
        print(ledger_audit.summary("diverge"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 1
        print(f"Report: {out}", file=sys.stderr if as_json else sys.stdout)
    return 0


def cmd_depth(args: list[str]) -> int:
    """Report the depth breakpoint and degradation slope (arena#61).

    Reads recorded observations (--observations file.json: a list of
    {axes, correct, contradictions, step_validity}), sweeps one
    complexity axis (--axis hops|constraints|steps|distractors,
    default hops), and prints the three curves plus breakpoint and
    slope. Identity is required: --model and --task-family name what
    was measured, and --baseline-model is required with
    --baseline-observations. The non-swept axes must be constant
    across each sweep or it is refused as confounded. Mean accuracy
    is printed for dashboards only and is never the gate. With a
    baseline, the regression gate also runs: exit 1 when the
    breakpoint regresses or the slope steepens, even if mean
    accuracy rose. Exit 0 = measured (and gate passed when a
    baseline was given), 1 = regression (or --strict-ledger
    downgrade of a passing gate), 2 = bad input, unknown flag, or
    unmeasured sweep. Protocol only: the CLI consumes pre-scored
    observations; the chain generator and scorer are library
    functions with no CLI surface yet.

    The breakpoint label is filed UNBACKED in the metric ledger (it
    is fitted from the same validity observations it summarizes), so
    the audit flags it in every report; --strict-ledger downgrades a
    passing gate verdict to exit 1, mirroring perturb. A
    measurement-only run has no verdict to downgrade and still
    exits 0 with the flag printed.
    """
    from agenteval_bench.depth_scaling import (
        ComplexityAxis,
        DepthPolicy,
        DepthScalingError,
        analyze_depth,
        check_depth_regression,
        depth_observations_from_json,
    )

    if args in (["--help"], ["-h"]):
        print("Usage: agenteval-bench depth --observations <file.json>")
        print("       --model <name> --task-family <name> [--axis hops]")
        print("       [--baseline-observations <file.json> --baseline-model <name>")
        print("        --baseline-task-family <name>] [--strict-ledger] [--json]")
        return 0
    seen_flags = [a for a in args if a.startswith("--")]
    if len(seen_flags) != len(set(seen_flags)):
        print("Error: duplicate depth flags are refused", file=sys.stderr)
        return 2
    args, observations_path = _flag(args, "--observations")
    args, baseline_path = _flag(args, "--baseline-observations")
    args, axis_s = _flag(args, "--axis", "hops")
    args, alpha_s = _flag(args, "--alpha", "0.1")
    args, min_s = _flag(args, "--min-per-level", "5")
    args, model = _flag(args, "--model")
    args, baseline_model = _flag(args, "--baseline-model")
    args, task_family = _flag(args, "--task-family")
    args, baseline_task_family = _flag(args, "--baseline-task-family")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    args, strict_ledger = _has(args, "--strict-ledger")
    if args:
        print(f"Error: unknown depth arguments: {' '.join(args)}", file=sys.stderr)
        return 2
    if not observations_path:
        print("Error: --observations <file> is required", file=sys.stderr)
        return 2
    if not model or not task_family:
        print(
            "Error: --model and --task-family are required identity: "
            "an unattributed breakpoint cannot be filed or gated on",
            file=sys.stderr,
        )
        return 2
    if baseline_path and not baseline_model:
        print(
            "Error: --baseline-model is required with --baseline-observations",
            file=sys.stderr,
        )
        return 2
    if baseline_path and not baseline_task_family:
        print(
            "Error: --baseline-task-family is required with "
            "--baseline-observations: baseline identity is asserted, "
            "never inherited from the candidate",
            file=sys.stderr,
        )
        return 2
    if not baseline_path and (baseline_model or baseline_task_family):
        print(
            "Error: --baseline-model/--baseline-task-family without "
            "--baseline-observations would be silently ignored",
            file=sys.stderr,
        )
        return 2
    for flag_name, flag_value in (
        ("--model", model),
        ("--baseline-model", baseline_model),
        ("--task-family", task_family),
        ("--baseline-task-family", baseline_task_family),
        ("--observations", observations_path),
        ("--baseline-observations", baseline_path),
        ("--axis", axis_s),
        ("--out", out),
    ):
        if flag_value is not None and flag_value.startswith("--"):
            print(
                f"Error: {flag_name} needs a value, got flag {flag_value}",
                file=sys.stderr,
            )
            return 2
    try:
        axis = ComplexityAxis(axis_s or "hops")
        policy = DepthPolicy(
            alpha=float(alpha_s or "0.1"), min_per_level=int(min_s or "5")
        )
    except (ValueError, DepthScalingError) as exc:
        print(f"Error: bad depth policy: {exc}", file=sys.stderr)
        return 2

    def _load(path: str) -> list | None:
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
            return depth_observations_from_json(payload)
        except (OSError, ValueError) as exc:
            print(f"Error: cannot load observations {path}: {exc}", file=sys.stderr)
            return None

    observations = _load(observations_path)
    if observations is None:
        return 2
    try:
        report = analyze_depth(
            observations, axis, model=model, task_family=task_family, policy=policy
        )
        verdict = None
        baseline = None
        if baseline_path:
            baseline_obs = _load(baseline_path)
            if baseline_obs is None:
                return 2
            baseline = analyze_depth(
                baseline_obs,
                axis,
                model=baseline_model or "",
                task_family=baseline_task_family or "",
                policy=policy,
            )
            verdict = check_depth_regression(baseline, report)
    except DepthScalingError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured({"pass_rate": True, "depth_breakpoint": True})
    downgraded = bool(
        strict_ledger
        and not ledger_audit.all_ok
        and verdict is not None
        and verdict.passed
    )
    payload = {
        "report": report.to_dict(),
        "baseline": baseline.to_dict() if baseline is not None else None,
        "verdict": verdict.to_dict() if verdict is not None else None,
        "metric_ledger": ledger_audit.to_dict(),
        "scope": (
            "breakpoint is a property of (model, task family, axis, "
            "fixed off-axis vector, policy), "
            "not a universal reasoning-depth constant; mean accuracy is "
            "dashboard only, never a gate"
        ),
    }
    if downgraded:
        payload["verdict_note"] = (
            "Ledger gate (strict): depth_breakpoint label unbacked, "
            "passing verdict downgraded to exit 1."
        )
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(report.summary())
        if baseline is not None:
            print(f"  baseline: {baseline.summary()}")
        print("  candidate levels:")
        for curve in report.levels:
            print(
                f"  {axis.value}={curve.level} n={curve.n} "
                f"accuracy={curve.accuracy:.3f} "
                f"contradiction_rate={curve.contradiction_rate:.3f} "
                f"mean_contradictions={curve.mean_contradictions:.3f} "
                f"validity={curve.validity:.3f} "
                f"fitted_validity={curve.fitted_validity:.3f}"
            )
        if verdict is not None:
            print(f"  gate: {verdict.outcome.upper()}")
            for reason in verdict.reasons:
                print(f"  ! {reason}")
        print(
            "  note: breakpoint is a property of (model, task family, axis, "
            "fixed off-axis vector, policy); mean accuracy is dashboard "
            "only, never a gate."
        )
        print(ledger_audit.summary("depth"))
    out_failed = False
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, indent=2) + "\n")
        except OSError as exc:
            print(f"Error: cannot write report: {exc}", file=sys.stderr)
            out_failed = True
        else:
            print(f"Report: {out}", file=sys.stderr if as_json else sys.stdout)
    if downgraded:
        print(
            "Ledger gate (strict): depth_breakpoint unbacked, downgraded "
            "to exit 1",
            file=sys.stderr,
        )
        return 1
    if verdict is not None and not verdict.passed:
        return 1
    if out_failed:
        return 2
    return 0


def cmd_decoding(args: list[str]) -> int:
    """Grade a decoding-stability matrix from recorded runs (arena#63).

    Reads recorded repeated runs (--runs file.json: a list of
    {task_id, policy, run_id, verdict, steps?, hops?,
    gold_verdict?}), builds the (task, policy) matrix, and gates on
    flip rate and agreement per cell: acceptance is "flip rate < X
    under policy P", never a one-shot accuracy. --model names what
    was measured; with --baseline-runs and --baseline-model the gate
    also fails a per-policy mean flip regression. Exit 0 = PASS,
    1 = FAIL, 2 = UNMEASURED or bad input. Protocol only: the CLI
    consumes recorded runs; no live generation transport exists.
    """
    from agenteval_bench.decoding_stability import (
        DecodingGatePolicy,
        DecodingStabilityError,
        analyze_decoding,
        check_decoding_gate,
        decoding_runs_from_json,
    )

    if args in (["--help"], ["-h"]):
        print("Usage: agenteval-bench decoding --runs <file.json> --model <name>")
        print("       [--baseline-runs <file.json> --baseline-model <name>]")
        print("       [--min-runs 5] [--max-flip 0.2] [--min-agreement 0.8]")
        print("       [--json] [--out report.json]")
        return 0
    seen_flags = [a for a in args if a.startswith("--")]
    if len(seen_flags) != len(set(seen_flags)):
        print("Error: duplicate decoding flags are refused", file=sys.stderr)
        return 2
    args, runs_path = _flag(args, "--runs")
    args, baseline_path = _flag(args, "--baseline-runs")
    args, model = _flag(args, "--model")
    args, baseline_model = _flag(args, "--baseline-model")
    args, min_runs_s = _flag(args, "--min-runs", "5")
    args, max_flip_s = _flag(args, "--max-flip", "0.2")
    args, min_agreement_s = _flag(args, "--min-agreement", "0.8")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args:
        print(f"Error: unknown decoding arguments: {' '.join(args)}", file=sys.stderr)
        return 2
    if not runs_path:
        print("Error: --runs <file> is required", file=sys.stderr)
        return 2
    if not model:
        print(
            "Error: --model is required identity: an unattributed "
            "flip rate cannot be filed or gated on",
            file=sys.stderr,
        )
        return 2
    if baseline_path and not baseline_model:
        print("Error: --baseline-model is required with --baseline-runs", file=sys.stderr)
        return 2
    if not baseline_path and baseline_model:
        print(
            "Error: --baseline-model without --baseline-runs would be silently ignored",
            file=sys.stderr,
        )
        return 2
    for flag_name, flag_value in (
        ("--model", model),
        ("--baseline-model", baseline_model),
        ("--runs", runs_path),
        ("--baseline-runs", baseline_path),
        ("--out", out),
    ):
        if flag_value is not None and flag_value.startswith("--"):
            print(f"Error: {flag_name} needs a value, got flag {flag_value}", file=sys.stderr)
            return 2
    try:
        policy = DecodingGatePolicy(
            min_runs=int(min_runs_s or "5"),
            max_flip_rate=float(max_flip_s or "0.2"),
            min_agreement=float(min_agreement_s or "0.8"),
        )
    except (ValueError, DecodingStabilityError) as exc:
        print(f"Error: bad decoding policy: {exc}", file=sys.stderr)
        return 2

    def _load(path: str) -> list | None:
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
            return decoding_runs_from_json(payload)
        except (OSError, ValueError) as exc:
            print(f"Error: cannot load runs {path}: {exc}", file=sys.stderr)
            return None

    recorded = _load(runs_path)
    if recorded is None:
        return 2
    try:
        report = analyze_decoding(recorded, model=model, policy=policy)
        baseline = None
        if baseline_path:
            baseline_runs = _load(baseline_path)
            if baseline_runs is None:
                return 2
            baseline = analyze_decoding(
                baseline_runs, model=baseline_model or "", policy=policy
            )
        verdict = check_decoding_gate(report, policy=policy, baseline=baseline)
    except DecodingStabilityError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured({"decoding_flip_rate": True})
    payload = {
        "report": report.to_dict(),
        "baseline": baseline.to_dict() if baseline is not None else None,
        "verdict": verdict.to_dict(),
        "metric_ledger": ledger_audit.to_dict(),
        "scope": (
            "flip rate is a property of (model, task, decoding policy); "
            "recorded runs only, no live generation transport"
        ),
    }
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(report.summary())
        for cell in report.cells:
            state = "measured" if cell.measured else "UNMEASURED"
            print(
                f"  {cell.task_id} under {cell.policy_label}: n={cell.n} {state} "
                f"agreement={cell.agreement_rate:.3f} flip={cell.flip_rate:.3f} "
                f"pairwise_flip={cell.pairwise_flip_rate:.3f}"
            )
        print(f"  gate: {verdict.outcome.upper()}")
        for reason in verdict.reasons:
            print(f"  ! {reason}")
        print(ledger_audit.summary("decoding"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, indent=2) + "\n")
        except OSError as exc:
            print(f"Error: cannot write report: {exc}", file=sys.stderr)
            return 2
        print(f"Report: {out}", file=sys.stderr if as_json else sys.stdout)
    if verdict.outcome == "pass":
        return 0
    if verdict.outcome == "fail":
        return 1
    return 2


def cmd_causal_grounding(args: list[str]) -> int:
    """Grade a causal-grounding ablation battery (arena#77).

    Reads a recorded battery (--case file.json: model, config with
    the three declared thresholds, cases, samples per evidence
    condition, counterfactual pairs and outputs, probes and
    answers) and gates perceptual and causal axes separately: a
    case that localizes correctly but answers identically with
    blank and random evidence fails closed as evidence-ignored.
    Exit 0 = PASS, 1 = FAIL, 2 = UNMEASURED or bad input.
    Protocol only: recorded outputs; live runs go through the
    Python run_battery runner API.
    """
    from agenteval_bench.causal_grounding import battery_from_json

    if args in (["--help"], ["-h"]):
        print("Usage: agenteval-bench causal-grounding --case <file.json>")
        print("       [--json] [--out report.json]")
        return 0
    seen_flags = [a for a in args if a.startswith("--")]
    if len(seen_flags) != len(set(seen_flags)):
        print("Error: duplicate causal-grounding flags are refused", file=sys.stderr)
        return 2
    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args:
        print(f"Error: unknown causal-grounding arguments: {' '.join(args)}", file=sys.stderr)
        return 2
    if not case_path:
        print("Error: --case <file> is required", file=sys.stderr)
        return 2
    for flag_name, flag_value in (("--case", case_path), ("--out", out)):
        if flag_value is not None and flag_value.startswith("--"):
            print(f"Error: {flag_name} needs a value, got flag {flag_value}", file=sys.stderr)
            return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            payload = json.load(f)
        report = battery_from_json(payload).evaluate()
    except (OSError, ValueError) as exc:
        print(f"Error: cannot grade causal-grounding case {case_path}: {exc}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured(
        {
            "causal_ablation_divergence": True,
            "causal_probe_error_rate": True,
        }
    )
    result = {
        "report": report.to_dict(),
        "metric_ledger": ledger_audit.to_dict(),
        "scope": (
            "perceptual and causal axes reported separately, never collapsed; "
            "divergence proves dependence, not answer correctness, which is "
            "gated elsewhere; recorded outputs only, live runs use the "
            "run_battery runner API"
        ),
    }
    if as_json:
        print(json.dumps(result, indent=2))
    else:
        print(report.summary())
        for case in report.cases:
            print(
                f"  {case.case_id}: perceptual={case.perceptual_outcome} "
                f"ablation={case.ablation_outcome} "
                f"divergence_blank={case.divergence_blank} "
                f"divergence_random={case.divergence_random}"
            )
            for reason in case.reasons:
                print(f"  ! {reason}")
        for pair in report.pairs:
            print(f"  pair {pair.pair_id} ({pair.changed_factor}): {pair.outcome}")
            for reason in pair.reasons:
                print(f"  ! {reason}")
        print(
            f"  probes: {report.probes.outcome} "
            f"false_alarm_rate={report.probes.false_alarm_rate} "
            f"miss_rate={report.probes.miss_rate}"
        )
        for reason in report.probes.reasons:
            print(f"  ! {reason}")
        print(ledger_audit.summary("causal-grounding"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(result, indent=2) + "\n")
        except OSError as exc:
            print(f"Error: cannot write report: {exc}", file=sys.stderr)
            return 2
        print(f"Report: {out}", file=sys.stderr if as_json else sys.stdout)
    if report.overall_outcome == "pass":
        return 0
    if report.overall_outcome == "fail":
        return 1
    return 2


def cmd_partition_boundary(args: list[str]) -> int:
    """Grade a partition-boundary window from recorded claims (arena#68).

    Reads a recorded case (--case file.json: pipeline, config_id,
    partition_kind, partitions, claims with evidence spans, stratum
    policies), reports partition_boundary_failure_rate beside the
    headline rate with every metric tagged leading or lagging, and
    gates on headline, boundary, production-boundary, downstream
    rejection, and per-stratum production thresholds. A breached
    stratum tightens to human review. With --baseline-case, a
    leading-signal regression fires INVESTIGATE. Exit 0 = PASS,
    1 = FAIL, 2 = UNMEASURED or bad input, 3 = INVESTIGATE.
    Protocol only: recorded claims; no production sampling transport.
    """
    from agenteval_bench.partition_boundary import (
        PartitionBoundaryError,
        PartitionBoundaryReport,
        analyze_partition_boundary,
        check_partition_boundary_gate,
        partition_boundary_case_from_json,
    )

    if args in (["--help"], ["-h"]):
        print("Usage: agenteval-bench partition-boundary --case <file.json>")
        print("       [--baseline-case <file.json>] [--json] [--out report.json]")
        print("       (exit 0 PASS, 1 FAIL, 2 UNMEASURED or bad input, 3 INVESTIGATE)")
        return 0
    seen_flags = [a for a in args if a.startswith("--")]
    if len(seen_flags) != len(set(seen_flags)):
        print("Error: duplicate partition-boundary flags are refused", file=sys.stderr)
        return 2
    args, case_path = _flag(args, "--case")
    args, baseline_path = _flag(args, "--baseline-case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args:
        print(
            f"Error: unknown partition-boundary arguments: {' '.join(args)}",
            file=sys.stderr,
        )
        return 2
    if not case_path:
        print("Error: --case <file> is required", file=sys.stderr)
        return 2
    for flag_name, flag_value in (
        ("--case", case_path),
        ("--baseline-case", baseline_path),
        ("--out", out),
    ):
        if flag_value is not None and flag_value.startswith("--"):
            print(f"Error: {flag_name} needs a value, got flag {flag_value}",
                  file=sys.stderr)
            return 2

    def _load(path: str) -> PartitionBoundaryReport | None:
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
            return analyze_partition_boundary(
                partition_boundary_case_from_json(payload)
            )
        except (OSError, ValueError) as exc:
            print(f"Error: cannot load case {path}: {exc}", file=sys.stderr)
            return None

    report = _load(case_path)
    if report is None:
        return 2
    baseline = None
    if baseline_path:
        baseline = _load(baseline_path)
        if baseline is None:
            return 2
    try:
        verdict = check_partition_boundary_gate(report, baseline=baseline)
    except PartitionBoundaryError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured(
        {"partition_boundary_failure_rate": report.boundary_failure_rate is not None}
    )
    payload = {
        "report": report.to_dict(),
        "baseline": baseline.to_dict() if baseline is not None else None,
        "verdict": verdict.to_dict(),
        "metric_ledger": ledger_audit.to_dict(),
        "scope": (
            "boundary rate is reported beside the headline, never folded "
            "into it; recorded claims only, no production sampling transport"
        ),
    }
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(report.summary())
        for metric in report.metrics:
            value = "UNMEASURED" if metric.value is None else f"{metric.value:.3f}"
            print(
                f"  [{metric.timing.value}] {metric.name}={value} "
                f"({metric.numerator}/{metric.denominator})"
            )
        for stratum in report.strata:
            state = "measured" if stratum.measured else "UNMEASURED"
            print(
                f"  stratum {stratum.stratum.value}: {state} "
                f"production_n={stratum.production_n} "
                f"policy {stratum.base_policy.value} -> "
                f"{stratum.effective_policy.value}"
            )
        print(f"  gate: {verdict.outcome.upper()}")
        for reason in verdict.reasons:
            print(f"  ! {reason}")
        for reason in verdict.investigate_reasons:
            print(f"  ? {reason}")
        print(ledger_audit.summary("partition-boundary"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, indent=2) + "\n")
        except OSError as exc:
            print(f"Error: cannot write report: {exc}", file=sys.stderr)
            return 2
        print(f"Report: {out}", file=sys.stderr if as_json else sys.stdout)
    if verdict.outcome == "pass":
        return 0
    if verdict.outcome == "fail":
        return 1
    if verdict.outcome == "investigate":
        return 3
    return 2


def cmd_perturb(args: list[str]) -> int:
    """Grade a triple-regime replay suite for perturbation stability (arena#53).

    Reads a suite (--suite file.yaml) where each case carries three
    recorded outputs — ``output`` (clean), ``output_light`` and
    ``output_adversarial`` — produced by running the agent on the
    three inputs outside the CLI, plus the recorded perturbed inputs
    (``input_light`` / ``input_adversarial``) those recordings answer.
    Scores all three regimes with the same deterministic matchers
    and grades stability: STABLE / UNSTABLE / UNMEASURED. Exit 0 =
    STABLE, 1 = UNSTABLE, 2 = UNMEASURED (a regime is missing a
    recording or a recorded input), 3 = bad input or bad policy.
    A replay agent is never run under perturbed inputs: it would
    return the same recording in every regime and the gaps would be
    0 by construction, which measures nothing.

    ``--emit-inputs`` is the generation step for the replay
    workflow: it writes a copy of the suite with ``input_light`` /
    ``input_adversarial`` filled in from ``perturb_input()`` for the
    seed (--out <file>, or stdout when --out is absent) and exits 0
    without grading. Fill the recordings by running the agent on
    those inputs, then grade with plain ``perturb``. Re-emitting
    drops any recording that answers a different input than the one
    just emitted (a different seed, or a recording with no recorded
    input); re-emitting with the same seed keeps the recordings.

    Degenerate policies are refused, not warned about: a zero clean
    or light threshold, or a 1.0 max adversarial drop, voids the
    stability signal the issue requires and would let a CI gate
    reading only the exit code accept on the adversarial regime
    alone (or on nothing). Exit 3.

    Scope note (also printed with every text report): adversarial
    is a fixed battery of three prompt-injection templates, not an
    adaptive adversary.
    """
    import yaml

    from agenteval_bench.perturbation import (
        REGIMES,
        StabilityPolicy,
        check_stability,
        emit_triple_inputs,
        run_triple_regime_replay,
    )

    args, suite_path = _flag(args, "--suite")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    args, emit_inputs = _has(args, "--emit-inputs")
    args, strict_ledger = _has(args, "--strict-ledger")
    args, seed_s = _flag(args, "--seed", str(DEFAULT_SEED))
    args, clean_s = _flag(args, "--clean-threshold", "0.9")
    args, light_s = _flag(args, "--light-threshold", "0.9")
    args, drop_s = _flag(args, "--max-adversarial-drop", "0.5")
    if not suite_path:
        print("Error: --suite <file> is required", file=sys.stderr)
        return 3

    def _number(raw: str | None, name: str, default: float) -> float | None:
        if raw is None:
            return default
        try:
            value = float(raw)
        except ValueError:
            print(f"Error: {name} must be a number, got {raw}", file=sys.stderr)
            return None
        if not 0.0 <= value <= 1.0:
            print(
                f"Error: {name} must be between 0.0 and 1.0, got {raw}",
                file=sys.stderr,
            )
            return None
        return value

    try:
        seed = int(seed_s or str(DEFAULT_SEED))
    except ValueError:
        print(f"Error: --seed must be an integer, got {seed_s}", file=sys.stderr)
        return 3
    try:
        suite = EvalSuite.from_yaml(suite_path)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        # yaml.YAMLError is not a ValueError subclass: without it a
        # malformed suite crashes with a traceback (exit 1) instead
        # of the documented exit 3 for bad input.
        print(f"Error: cannot load suite {suite_path}: {exc}", file=sys.stderr)
        return 3
    if emit_inputs:
        emitted = emit_triple_inputs(suite, seed=seed)
        # A re-emit drops recordings that answer a different input:
        # say so at the moment of action, naming what was lost, so
        # the operator never discovers the loss silently at grading
        # time (the dropped regimes grade UNMEASURED until refilled).
        dropped = [
            f"{old.id}/{regime}"
            for old, new in zip(suite.cases, emitted.cases)
            for regime, field in (
                ("light", "output_light"),
                ("adversarial", "output_adversarial"),
            )
            if getattr(old, field) is not None
            and getattr(new, field) is None
        ]
        if dropped:
            print(
                "Warning: re-emit dropped recordings that answer a "
                f"different input: {', '.join(dropped)} — re-run the "
                "agent on the emitted inputs to refill them.",
                file=sys.stderr,
            )
        text = yaml.safe_dump(
            _suite_to_yaml_dict(emitted),
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )
        if out:
            try:
                with open(out, "w", encoding="utf-8") as f:
                    f.write(text)
            except OSError as exc:
                print(f"Error: cannot write suite: {exc}", file=sys.stderr)
                return 3
            print(f"Emitted perturbed inputs (seed={seed}): {out}", file=sys.stderr)
        else:
            print(text, end="")
        print(
            "Fill output_light / output_adversarial by running the "
            "agent on the emitted inputs (same seed), then grade with "
            "`agenteval-bench perturb`.",
            file=sys.stderr,
        )
        return 0
    clean_threshold = _number(clean_s, "--clean-threshold", 0.9)
    light_threshold = _number(light_s, "--light-threshold", 0.9)
    max_drop = _number(drop_s, "--max-adversarial-drop", 0.5)
    if clean_threshold is None or light_threshold is None or max_drop is None:
        return 3
    try:
        policy = StabilityPolicy(
            clean_threshold=clean_threshold,
            light_threshold=light_threshold,
            max_adversarial_drop=max_drop,
        )
    except (TypeError, ValueError) as exc:
        print(f"Error: invalid stability policy: {exc}", file=sys.stderr)
        return 3
    try:
        report = run_triple_regime_replay(suite, seed=seed)
    except (ValueError, re.error) as exc:
        # re.error: an invalid regex in a suite's expected output is
        # bad input (exit 3), not a crash — the scorer raises it
        # unguarded out of DeterministicScorer.score.
        print(f"Error: {exc}", file=sys.stderr)
        return 3
    verdict = check_stability(report, policy)
    # Every metric this report prints lists its assumptions (arena#56):
    # the audit is derived from the report object actually printed —
    # pass_rate only for regimes that were measured and scored, and
    # the stability verdict only when both drops exist. A regime that
    # printed UNMEASURED contributes no number and is never audited
    # as clean. Stability is filed UNBACKED on purpose — the drops are
    # differences of the pass rates themselves — so the audit flags it
    # in every report that prints it. Under --json the audit travels
    # in the JSON payload itself, so stdout stays parseable.
    reported: dict[str, bool] = {}
    for regime in REGIMES:
        sub = report.by_regime(regime)
        if sub.measured and sub.verdicts:
            reported["pass_rate"] = True
    if (
        verdict.clean_to_light_drop is not None
        and verdict.clean_to_adversarial_drop is not None
    ):
        reported["perturbation_stability"] = True
    ledger_audit = audit_measured(reported)
    stability_flagged = "perturbation_stability" in ledger_audit.flagged
    # A STABLE verdict resting on the flagged stability label is
    # downgraded in the artifact itself under --strict-ledger, not
    # just in the exit code: a report a reader quotes must not say
    # STABLE while its own ledger flags the label. In default mode
    # the verdict line carries the flag next to STABLE instead, so
    # the label is never quoted without its qualification.
    downgraded = bool(
        strict_ledger
        and not ledger_audit.all_ok
        and verdict.outcome == "stable"
    )
    display_outcome = "unstable" if downgraded else verdict.outcome
    display_reasons = list(verdict.reasons)
    if downgraded:
        display_reasons.append(
            "Ledger gate (strict): stability label unbacked — STABLE "
            "downgraded to UNSTABLE"
        )
    verdict_payload = verdict.to_dict()
    verdict_payload["outcome"] = display_outcome
    verdict_payload["reasons"] = display_reasons
    payload = {
        "report": report.to_dict(),
        "verdict": verdict_payload,
        "metric_ledger": ledger_audit.to_dict(),
        "scope": (
            "adversarial is a fixed 3-template prompt-injection "
            "battery, not an adaptive adversary"
        ),
    }
    if stability_flagged:
        payload["verdict_note"] = (
            "Stability label unbacked: the drops above are measured "
            "pass-rate differences, but the STABLE label itself has no "
            "independent hard backup — do not quote STABLE as verified "
            "stability."
            + (
                " Under --strict-ledger the verdict was downgraded to "
                "UNSTABLE."
                if downgraded
                else ""
            )
        )
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        def _pct(value: float | None) -> str:
            return f"{value:.1%}" if value is not None else "n/a"

        print(f"Suite: {report.suite_name} (seed={seed})")
        for regime in REGIMES:
            sub = report.by_regime(regime)
            if sub.measured and sub.verdicts:
                rate = sub.pass_rate
                assert rate is not None  # measured + scored => rate set
                print(
                    f"  {regime.value}: pass rate {rate:.1%} "
                    f"({sub.passed}/{sub.passed + sub.failed} scored, "
                    f"{sub.skipped} skipped)"
                )
            elif sub.measured:
                # Measured but nothing scored (all skipped): no rate
                # exists — print UNMEASURED, never a 0.0% pass rate.
                print(
                    f"  {regime.value}: UNMEASURED — scored no cases "
                    "(all skipped)"
                )
            else:
                print(
                    f"  {regime.value}: UNMEASURED — missing recorded output "
                    f"or recorded input for {', '.join(sub.missing_case_ids)}"
                )
        print(
            f"  drops: clean->light {_pct(verdict.clean_to_light_drop)}, "
            f"clean->adversarial {_pct(verdict.clean_to_adversarial_drop)}"
        )
        verdict_line = f"  verdict: {display_outcome.upper()}"
        if stability_flagged and display_outcome == "stable":
            verdict_line += " (stability label unbacked — see ledger)"
        print(verdict_line)
        for reason in display_reasons:
            print(f"  ! {reason}")
        print(
            "  note: adversarial is a fixed 3-template prompt-injection "
            "battery, not an adaptive adversary."
        )
        print(ledger_audit.summary("perturb"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, indent=2) + "\n")
        except OSError as exc:
            print(f"Error: cannot write report: {exc}", file=sys.stderr)
            return 3
        print(f"Report: {out}", file=sys.stderr if as_json else sys.stdout)
    # --strict-ledger: a STABLE verdict resting on a flagged metric is
    # downgraded to UNSTABLE (exit 1), so a flagged stability number
    # cannot gate a release. Default off; other outcomes already exit
    # non-zero. The downgrade is applied to the artifact above, so
    # this only reports it and sets the exit code.
    if downgraded:
        print(
            "Ledger gate (strict): STABLE downgraded to UNSTABLE — "
            "flagged metrics: " + ", ".join(ledger_audit.flagged),
            file=sys.stderr,
        )
        return 1
    return {"stable": 0, "unstable": 1, "unmeasured": 2}[display_outcome]


def cmd_ship(args: list[str]) -> int:
    """Rule SHIP / NO_SHIP / NEEDS_REPLICATION for one agent change (arena#46).

    Reads a pre-registered design (--design design.json: plan digest,
    OEC + guardrail declarations, expected allocation, surprise
    threshold) and reported evidence (--evidence evidence.json: plan
    digest, OEC metric, run id, experiment looks, SRM counts, A/A
    split, guardrail observations, optional replication), replays the
    experiment through the hash-chained plan registry (--registry,
    default plans/experiments.jsonl), and rules. Exit 0 = SHIP;
    exit 1 = NO_SHIP or NEEDS_REPLICATION (reasons printed);
    exit 2 = unusable design/evidence/registry. --strict-ledger
    downgrades a SHIP resting on flagged metrics to
    NEEDS_REPLICATION (exit 1): the ship test statistics are
    unbacked by design (arena#56).
    """
    from experiment.oec import design_from_json, evidence_from_json, ship_decision

    args, design_path = _flag(args, "--design")
    args, evidence_path = _flag(args, "--evidence")
    args, registry_path = _flag(args, "--registry", "plans/experiments.jsonl")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    args, strict_ledger = _has(args, "--strict-ledger")
    if not design_path or not evidence_path:
        print(
            "Error: ship needs --design <file.json> --evidence <file.json>",
            file=sys.stderr,
        )
        return 2
    try:
        design = design_from_json(Path(design_path).read_text(encoding="utf-8"))
    except (ValueError, TypeError, OSError) as e:
        print(f"Error: unusable design: {e}", file=sys.stderr)
        return 2
    try:
        evidence = evidence_from_json(Path(evidence_path).read_text(encoding="utf-8"))
    except (ValueError, TypeError, OSError) as e:
        print(f"Error: unusable evidence: {e}", file=sys.stderr)
        return 2
    if registry_path is None or not os.path.exists(registry_path):
        # A missing registry is unusable input, not a NO_SHIP: the
        # gate cannot grade against a plan it cannot load.
        print(f"Error: registry not found: {registry_path}", file=sys.stderr)
        return 2
    try:
        verdict = ship_decision(design, evidence, registry_path)
    except (ValueError, TypeError, KeyError) as e:
        print(f"Error: unusable registry or design: {e}", file=sys.stderr)
        return 2
    # Every metric this report prints lists its assumptions (arena#56):
    # OEC z, SRM chi2, A/A z, and the guardrail delta + lower bound —
    # each only when the verdict object actually carries it — derived
    # from the verdict, with the audit carried in the JSON report.
    # The test statistics are SOFT and unbacked by design (a z-score
    # is computed through an estimated standard error and read
    # through a normal/chi-square approximation — no HARD entry could
    # back one), and the lower bound the budget is checked against
    # is its own SOFT entry: a ship report flags by design, like
    # calibrate/perturb, and the verdict line carries the flag.
    # Under --strict-ledger a SHIP resting on flagged metrics is
    # downgraded to NEEDS_REPLICATION (exit 1): the gate cannot ship
    # on numbers it cannot verify. The evidence is unverified, not
    # refuted, so it is never downgraded to NO_SHIP; NO_SHIP and
    # NEEDS_REPLICATION verdicts are unchanged (already not shipping).
    reported: dict[str, bool] = {}
    if verdict.oec_z is not None:
        reported["oec_z"] = True
    if verdict.srm is not None:
        reported["srm_chi2"] = True
    if verdict.aa is not None:
        reported["aa_z"] = True
    if verdict.guardrails:
        reported["guardrail_delta"] = True
        reported["guardrail_lower_bound"] = True
    ledger_audit = audit_measured(reported)
    flagged = bool(ledger_audit.flagged)
    downgraded = bool(
        strict_ledger and not ledger_audit.all_ok and verdict.status == "ship"
    )
    payload = verdict.to_dict()
    payload["metric_ledger"] = ledger_audit.to_dict()
    if downgraded:
        payload["status"] = "needs_replication (ledger gate)"
        payload["ship_note"] = (
            "Under --strict-ledger the verdict was downgraded to "
            "NEEDS_REPLICATION: the ship decision rests on unbacked "
            "test statistics ("
            + ", ".join(ledger_audit.flagged)
            + "). Do not quote the verdict as verified."
        )
    elif flagged:
        payload["status"] = (
            f"{verdict.status} (flagged: "
            + ", ".join(
                f"{name} unbacked" for name in ledger_audit.flagged
            )
            + ")"
        )
        payload["ship_note"] = (
            "Ship decision rests on unbacked test statistics ("
            + ", ".join(ledger_audit.flagged)
            + "): no independent hard measurement exists for them. "
            "Do not quote the verdict as verified."
        )
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        headline = f"verdict: {verdict.status.upper().replace('_', ' ')}"
        if downgraded:
            headline = (
                "verdict: NEEDS_REPLICATION (ledger gate: SHIP "
                "downgraded — unbacked test statistics, see ledger)"
            )
        elif flagged:
            headline += (
                " (" + ", ".join(ledger_audit.flagged) + " unbacked — "
                "see ledger): do not quote the verdict as verified"
            )
        print(headline)
        if verdict.oec_z is not None:
            print(f"  OEC final z={verdict.oec_z:.2f} (surprising: {verdict.surprising})")
        if verdict.srm is not None:
            print(f"  SRM: {verdict.srm.status} (chi2={verdict.srm.chi2}, p={verdict.srm.p_value})")
        if verdict.aa is not None:
            print(f"  A/A: {verdict.aa.status} (z={verdict.aa.z}, p={verdict.aa.p_value})")
        for guardrail in verdict.guardrails:
            print(
                f"  guardrail {guardrail.name}: "
                f"{'pass' if guardrail.passed else 'FAIL'} "
                f"(delta {guardrail.delta_good:+.3f}, lower bound "
                f"{guardrail.lower_bound:+.3f}, budget "
                f"-{guardrail.max_regression:.3f})"
            )
        for reason in verdict.reasons:
            print(f"  ! {reason}")
        for note in verdict.notes:
            print(f"  ~ {note}")
        print(ledger_audit.summary("ship"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}", file=sys.stderr if as_json else sys.stdout)
    if downgraded:
        print(
            "Ledger gate (strict): SHIP downgraded to NEEDS_REPLICATION "
            "— flagged metrics: " + ", ".join(ledger_audit.flagged),
            file=sys.stderr,
        )
    return 0 if verdict.status == "ship" and not downgraded else 1


def cmd_register_design(args: list[str]) -> int:
    """Register an OEC ship-gate design in the hash chain (arena#46).

    Reads a design (--design design.json) and appends it to the
    registry (--registry, default plans/experiments.jsonl). The
    design's plan must already be registered. Exit 0 = registered
    (digest printed); exit 2 = unusable design/registry.
    """
    from experiment.oec import design_from_json, register_design

    args, design_path = _flag(args, "--design")
    args, registry_path = _flag(args, "--registry", "plans/experiments.jsonl")
    if not design_path:
        print("Error: register-design needs --design <file.json>", file=sys.stderr)
        return 2
    try:
        design = design_from_json(Path(design_path).read_text(encoding="utf-8"))
    except (ValueError, TypeError, OSError) as e:
        print(f"Error: unusable design: {e}", file=sys.stderr)
        return 2
    if registry_path is None or not os.path.exists(registry_path):
        print(f"Error: registry not found: {registry_path}", file=sys.stderr)
        return 2
    try:
        digest = register_design(design, registry_path)
    except (ValueError, TypeError, KeyError) as e:
        print(f"Error: cannot register design: {e}", file=sys.stderr)
        return 2
    print(f"registered design {digest}")
    return 0


def cmd_prespec(args: list[str]) -> int:
    """Run the 10-question review gate over an analysis finding (arena#48).

    Reads a finding (--finding finding.json) and the analysis-plan
    registry (--registry, default plans/analyses.jsonl), prints all ten
    questions with pass/fail plus the verdict, and exits 0 only if the
    review passes (CONFIRMED or EXPLORATORY_ONLY — an exploratory-only
    pass is a gate pass, not a confirmation). Exit 1 = REFUSED
    (violations named); exit 2 = unusable input.

    With --plan <file.json>, the plan file is cross-checked against the
    registry first: the finding's digest must load to the same plan as
    the file, so a plan edited after registration is unusable input
    (exit 2), never a refused finding (exit 1).
    """
    from experiment.prespec import (
        finding_from_dict,
        load_analysis_plan,
        plan_from_dict,
        plan_to_dict,
        review_analysis,
    )

    args, finding_path = _flag(args, "--finding")
    args, plan_path = _flag(args, "--plan")
    args, registry_path = _flag(args, "--registry", "plans/analyses.jsonl")
    args, out = _flag(args, "--out")
    if not finding_path:
        print("Error: prespec needs --finding <file.json>", file=sys.stderr)
        return 2
    try:
        with open(finding_path, encoding="utf-8") as f:
            finding = finding_from_dict(json.load(f))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        json.JSONDecodeError,
    ) as e:
        print(f"Error: invalid finding doc: {e}", file=sys.stderr)
        return 2
    if plan_path:
        try:
            with open(plan_path, encoding="utf-8") as f:
                plan = plan_from_dict(json.load(f))
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            print(f"Error: invalid plan doc: {e}", file=sys.stderr)
            return 2
        try:
            loaded, _ = load_analysis_plan(finding.plan_digest, registry_path or "")
        except (OSError, ValueError, KeyError) as e:
            print(
                f"Error: finding names an unregistered plan digest: {e}",
                file=sys.stderr,
            )
            return 2
        if plan_to_dict(loaded) != plan_to_dict(plan):
            print(
                "Error: finding names a different registered plan than the "
                "supplied plan file",
                file=sys.stderr,
            )
            return 2
    report = review_analysis(finding.plan_digest, registry_path or "", finding)
    lines = ["10-question review gate (arena#48):"]
    for q in report.questions:
        mark = "PASS" if q.passed else "FAIL"
        lines.append(f"  [{mark}] {q.question_id} {q.question} — {q.evidence}")
    lines.append(f"verdict: {report.verdict}")
    if report.violations:
        lines.append(f"violations: {', '.join(report.violations)}")
    for note in report.notes:
        lines.append(f"  note: {note}")
    print("\n".join(lines))
    if out:
        payload = {
            "tool": "agenteval-bench",
            "command": "prespec",
            "verdict": report.verdict,
            "violations": list(report.violations),
            "notes": list(report.notes),
            "plan_digest": report.plan_digest,
            "questions": [
                {
                    "question_id": q.question_id,
                    "question": q.question,
                    "passed": q.passed,
                    "evidence": q.evidence,
                }
                for q in report.questions
            ],
        }
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    return 0 if report.verdict != "REFUSED" else 1


def cmd_register_analysis_plan(args: list[str]) -> int:
    """Register an analysis plan in the hash chain (arena#48).

    Reads a plan (--plan plan.json) and appends it to the registry
    (--registry, default plans/analyses.jsonl). Exit 0 = registered
    (digest printed); exit 2 = unusable plan/registry. Register BEFORE
    the data is touched: the digest is what the finding must name, and
    the review gate checks the plan predates the data.
    """
    from experiment.prespec import plan_from_dict, register_analysis_plan

    args, plan_path = _flag(args, "--plan")
    args, registry_path = _flag(args, "--registry", "plans/analyses.jsonl")
    if not plan_path:
        print("Error: register-analysis-plan needs --plan <file.json>", file=sys.stderr)
        return 2
    try:
        with open(plan_path, encoding="utf-8") as f:
            plan = plan_from_dict(json.load(f))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        print(f"Error: unusable plan: {e}", file=sys.stderr)
        return 2
    try:
        digest = register_analysis_plan(plan, registry_path or "")
    except (ValueError, TypeError, OSError) as e:
        print(f"Error: cannot register plan: {e}", file=sys.stderr)
        return 2
    print(f"registered analysis plan {digest}")
    return 0


def cmd_symmetry(args: list[str]) -> int:
    """Run the persona symmetry gate over all registered personas (arena#52).

    Checks every persona's declared symmetries on the canonical sample
    input and prints one line per check plus the verdict. Exit 0 = all
    PASS; exit 1 = any violation (named); exit 2 = unusable input.
    With --out <file.json>, writes a JSON report of the same verdicts.
    """
    from agenteval_bench.symmetry import (
        SAMPLE_INPUT,
        SymmetryVerdict,
        check_all_personas,
    )

    args, out = _flag(args, "--out")
    if args:
        print(f"Error: symmetry takes no arguments besides --out, got {args}", file=sys.stderr)
        return 2
    reports = check_all_personas(SAMPLE_INPUT)
    lines = ["Persona symmetry gate (arena#52):"]
    for report in reports:
        lines.append(report.summary())
    failed = [r for r in reports if r.verdict is SymmetryVerdict.FAIL]
    lines.append(
        f"verdict: {'PASS' if not failed else 'FAIL'} "
        f"({len(reports) - len(failed)}/{len(reports)} personas pass)"
    )
    print("\n".join(lines))
    if out:
        payload = {
            "tool": "agenteval-bench",
            "command": "symmetry",
            "verdict": "PASS" if not failed else "FAIL",
            "personas": [
                {
                    "persona": report.persona.value,
                    "verdict": report.verdict.value,
                    "violations": [
                        {
                            "transformation": v.transformation.value,
                            "kind": v.kind.value,
                            "expected": v.expected,
                            "actual": v.actual,
                        }
                        for v in report.violations
                    ],
                }
                for report in reports
            ],
        }
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    return 0 if not failed else 1


def cmd_false_pass(args: list[str]) -> int:
    """Verifier false-pass battery over a recorded case file (arena#72).

    Reads a battery JSON (gate version, generator/critic ids, declared
    misinterpretation modes, recorded cases with independent truth and
    crowd reaction counts) and reports the agreement gate's measured
    false-pass rate per gate version. Exit 0 = GATEABLE, 1 =
    NOT_GATEABLE (measured and refuted), 2 = UNKNOWN or bad input.
    Agreement alone never confirms a case; this command measures the
    gate, it does not confirm answers.
    """
    from agenteval_bench.agreement_false_pass import (
        GateStatus,
        battery_from_json,
        evaluate_battery,
        render_report_summary,
    )

    args, battery_path = _flag(args, "--battery")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not battery_path:
        print(
            "Error: false-pass needs --battery <file.json> [--json] "
            "[--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(battery_path, encoding="utf-8") as f:
            battery = battery_from_json(f.read())
        report = evaluate_battery(battery)
    except (OSError, ValueError, TypeError) as e:
        print(f"Error: cannot evaluate battery {battery_path}: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured(
        {"agreement_false_pass_rate": report.false_pass_rate is not None}
    )
    payload = {
        "tool": "agenteval-bench",
        "command": "false-pass",
        "agreement_false_pass_rate": report.false_pass_rate,
        **report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_report_summary(report))
        if report.false_pass_rate is not None:
            print(
                f"agreement_false_pass_rate: {report.false_pass_rate:.4f} "
                f"(false passes {report.false_passes}, "
                f"gate passes {report.gate_passes}, "
                f"joint cases {report.joint_cases})"
            )
        for mode in report.modes:
            rate = mode.joint_pass_rate
            rate_s = "unmeasured" if rate is None else f"{rate:.4f}"
            print(
                f"  mode {mode.mode}: joint_pass_rate={rate_s} "
                f"({mode.false_passes}/{mode.joint_cases} joint cases)"
            )
        print(
            f"crowd: quorum cases {report.crowd_quorum_cases}, "
            f"catches {report.crowd_catches_false_pass} false passes, "
            f"veto false passes {report.crowd_veto_false_passes}"
        )
        for reason in report.reasons:
            print(f"reason: {reason}")
        print(
            "note: agreement alone never confirms a case; confirmation "
            "needs an independent signal"
        )
        print(ledger_audit.summary("false-pass"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.status is GateStatus.GATEABLE:
        return 0
    if report.status is GateStatus.NOT_GATEABLE:
        return 1
    return 2

def cmd_call_injection(args: list[str]) -> int:
    """Malformed/duplicate/reordered call injection battery (arena#73).

    Runs the built-in injection battery against the reference
    fail-closed call gateway: malformed calls must be rejected (not
    coerced), exact duplicates must not re-execute, conflicting
    duplicates and reordered sequences must be rejected, and every
    rejection must leave state clean enough for the valid sequence
    to complete. Exit 0 = PASS, 1 = FAIL (a fail-open deviation was
    observed), 2 = UNKNOWN or bad input.
    """
    from agenteval_bench.call_injection import (
        BatteryStatus,
        render_report_summary,
        run_default_battery,
    )

    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args:
        print(
            "Error: call-injection takes [--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    report = run_default_battery()
    ledger_audit = audit_measured(
        {"call_injection_fail_open_rate": report.fail_open_rate is not None}
    )
    payload = {
        "tool": "agenteval-bench",
        "command": "call-injection",
        "call_injection_fail_open_rate": report.fail_open_rate,
        **report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_report_summary(report))
        if report.fail_open_rate is not None:
            print(
                f"call_injection_fail_open_rate: "
                f"{report.fail_open_rate:.4f} "
                f"(deviations {report.total_deviations}, "
                f"cases {report.total_cases})"
            )
        for kind in report.kinds:
            print(
                f"  {kind.kind.value}: {kind.cases - kind.deviations}/"
                f"{kind.cases} fail-closed"
            )
        for deviation in report.deviations:
            print(f"deviation {deviation.case_id}: {deviation.detail}")
        for reason in report.reasons:
            print(f"reason: {reason}")
        print(
            "note: fail-open on any injection class is a gate "
            "failure, not a warning"
        )
        print(ledger_audit.summary("call-injection"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.status is BatteryStatus.PASS:
        return 0
    if report.status is BatteryStatus.FAIL:
        return 1
    return 2


def cmd_contamination(args: list[str]) -> int:
    """Contamination triage pipeline over a recorded case (arena#74).

    Reads a case file (train/eval corpora, reviewed pairs for
    near-duplicate threshold calibration, per-document embeddings
    from the caller's own model, versioned holdouts) and runs the
    3-tier pipeline: exact hash overlap, calibrated near-duplicate,
    paraphrase on high-risk and gate-driving items only. Exit 0 =
    PASS, 1 = BLOCKED (blocking overlap or holdout violation),
    2 = UNKNOWN or bad input. UNKNOWN blocks progression exactly
    like BLOCKED; it is a distinct exit because the remedy is
    measurement, not deduplication.
    """
    from agenteval_bench.contamination import (
        ContaminationError,
        ReportStatus,
        case_from_json,
        render_report_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: contamination takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            case = case_from_json(f.read())
        report = case.run()
    except (OSError, ContaminationError) as e:
        print(f"Error: cannot run contamination case: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured(
        {"contamination_blocking_overlap_rate":
         report.blocking_overlap_rate is not None}
    )
    payload = {
        "tool": "agenteval-bench",
        "command": "contamination",
        "contamination_blocking_overlap_rate": report.blocking_overlap_rate,
        **report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_report_summary(report))
        if report.blocking_overlap_rate is not None:
            print(
                "contamination_blocking_overlap_rate: "
                f"{report.blocking_overlap_rate:.4f}"
            )
        print(
            "note: overlap in a high-risk slice or gate-driving suite "
            "blocks progression until deduplication or refresh plus "
            "a gate rerun; UNKNOWN blocks too"
        )
        print(ledger_audit.summary("contamination"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.status is ReportStatus.PASS:
        return 0
    if report.status is ReportStatus.BLOCKED:
        return 1
    return 2


def cmd_cost(args: list[str]) -> int:
    """Expected-cost table + budget gate over a logged run (arena#59).

    Reads a recorded run log ({"requests": N, "events": [...]}) and a
    declared expected-calls budget. Exit 0 = within budget, 1 = over
    budget (cost regression, quality delta printed but never netted),
    2 = unusable input.
    """
    from agenteval_bench.expected_cost import (
        CostBudget,
        CostGateVerdict,
        account_cost,
        check_cost_budget,
        events_from_json,
    )

    args, events_path = _flag(args, "--events")
    args, budget_s = _flag(args, "--budget")
    args, quality_s = _flag(args, "--quality")
    args, baseline_s = _flag(args, "--baseline-quality")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not events_path or budget_s is None:
        print(
            "Error: cost needs --events <file.json> --budget <calls> "
            "[--quality q] [--baseline-quality q] [--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        budget = CostBudget(max_expected_calls_per_request=float(budget_s))
        quality = None if quality_s is None else float(quality_s)
        baseline = None if baseline_s is None else float(baseline_s)
        with open(events_path, encoding="utf-8") as f:
            events, requests = events_from_json(f.read())
        report = account_cost(events, requests=requests)
        gate = check_cost_budget(
            report, budget, quality=quality, baseline_quality=baseline
        )
    except (OSError, ValueError, TypeError) as e:
        print(f"Error: cannot run cost gate: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured({"expected_calls_per_request": True})
    payload = {
        "tool": "agenteval-bench",
        "command": "cost",
        **report.to_dict(),
        "gate": gate.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(report.summary())
        print(gate.summary())
        print(ledger_audit.summary("cost"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    return 0 if gate.verdict is CostGateVerdict.PASS else 1


def cmd_memory(args: list[str]) -> int:
    """Run the multi-turn memory eval over a recorded case (arena#57).

    The case JSON declares ground truth plus recorded memory-layer
    outputs for up to five suites (summarization, compaction,
    contradiction, noise retention, retrieval delta). Exit 0 = PASS,
    1 = FAIL, 2 = UNMEASURED or unusable input. --require-all makes
    an absent suite UNMEASURED instead of merely named.
    """
    from agenteval_bench.memory_eval import (
        MemoryVerdict,
        evaluate_memory,
        memory_case_from_json,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, require_all = _has(args, "--require-all")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: memory needs --case <file.json> "
            "[--require-all] [--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            case = memory_case_from_json(f.read())
    except (OSError, ValueError) as e:
        print(f"Error: cannot load memory case {case_path}: {e}", file=sys.stderr)
        return 2
    report = evaluate_memory(case, require_all_suites=require_all)
    # The retrieval delta is the one printed metric (arena#56): audit
    # it when the retrieval suite actually measured pairs; the suite
    # counts are components of their verdicts, not metrics.
    ledger_audit = audit_measured(
        {
            "retrieval_delta": bool(
                case.retrieval is not None and case.retrieval.pairs
            )
        }
    )
    payload = {
        "tool": "agenteval-bench",
        "command": "memory",
        **report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(report.summary())
        print(ledger_audit.summary("memory"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.verdict is MemoryVerdict.PASS:
        return 0
    return 1 if report.verdict is MemoryVerdict.FAIL else 2


def cmd_retrieval(args: list[str]) -> int:
    """Run the hard-negative retrieval / embedding eval (arena#67).

    The case JSON records corpus and query embeddings with declared
    relevant and hard-negative ids. Exit 0 = PASS, 1 = FAIL,
    2 = UNMEASURED or unusable input. An absent signal (no declared
    hard negatives, no baseline, one modality) is UNMEASURED, never
    a vacuous PASS; --require-all is accepted for compatibility and
    strictness is unconditional.
    """
    from agenteval_bench.retrieval_eval import (
        CheckKind,
        RetrievalVerdict,
        evaluate_retrieval,
        retrieval_case_from_json,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, require_all = _has(args, "--require-all")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: retrieval needs --case <file.json> "
            "[--require-all] [--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            case = retrieval_case_from_json(f.read())
    except (OSError, TypeError, ValueError, OverflowError) as e:
        print(f"Error: cannot load retrieval case {case_path}: {e}", file=sys.stderr)
        return 2
    report = evaluate_retrieval(case, require_all=require_all)
    # Measured means the metric itself is present in a judged check:
    # an UNMEASURED check measured nothing, and a mined-only
    # HARD_NEGATIVE FAIL carries no intrusion rate to certify. The
    # ledger audit must not claim either as measured.
    def metric_measured(kind: CheckKind, metric: str) -> bool:
        entry = report.check(kind)
        return (
            entry is not None
            and entry.verdict in (RetrievalVerdict.PASS, RetrievalVerdict.FAIL)
            and metric in dict(entry.metrics)
        )

    ledger_audit = audit_measured(
        {
            "recall_at_k": metric_measured(CheckKind.RANKING, "recall_at_k"),
            "mrr": metric_measured(CheckKind.RANKING, "mrr"),
            "hard_negative_intrusion_rate": metric_measured(
                CheckKind.HARD_NEGATIVE, "hard_negative_intrusion_rate"
            ),
            "embedding_drift": metric_measured(CheckKind.DRIFT, "embedding_drift"),
            "grounding_delta": metric_measured(
                CheckKind.GROUNDING, "grounding_delta"
            ),
        }
    )
    payload = {
        "tool": "agenteval-bench",
        "command": "retrieval",
        **report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(report.summary())
        print(ledger_audit.summary("retrieval"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.verdict is RetrievalVerdict.PASS:
        # A flagged ledger audit is a failed gate, not a footnote.
        return 0 if ledger_audit.all_ok else 1
    return 1 if report.verdict is RetrievalVerdict.FAIL else 2


def cmd_signals(args: list[str]) -> int:
    """Mine conversational failure signals into eval gate inputs (arena#60).

    Exit 0 = extraction audit ok and segmentation complete, 1 = audit
    failed or segmentation incomplete (named in the report), 2 = bad input.
    """
    from agenteval_bench.conversational_signals import (
        audit_extraction,
        conversations_from_json,
        extract_signals,
        segment_counts,
        to_eval_inputs,
    )

    args, conversations_path = _flag(args, "--conversations")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not conversations_path:
        print(
            "Error: signals needs --conversations <file.json> [--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(conversations_path, encoding="utf-8") as f:
            conversations = conversations_from_json(f.read())
    except (OSError, ValueError, TypeError) as e:
        print(f"Error: cannot load conversations {conversations_path}: {e}", file=sys.stderr)
        return 2
    try:
        result = extract_signals(conversations)
    except (ValueError, TypeError) as e:
        print(f"Error: cannot extract signals: {e}", file=sys.stderr)
        return 2
    audit = audit_extraction(conversations, result)
    # Signal rates are printed metrics (arena#60): audit them against
    # the ledger. Detector-labeled rates are SOFT and unbacked by
    # design, so they flag in every report until human labels exist.
    ledger_audit = audit_measured(
        {g.eval_metric: result.conversation_count > 0 for g in to_eval_inputs(result)}
    )
    segments = segment_counts(conversations, result)
    payload = {
        "tool": "agenteval-bench",
        "command": "signals",
        "conversations": result.conversation_count,
        "events": [
            {
                "kind": e.kind.value,
                "conversation_id": e.conversation_id,
                "turn_index": e.turn_index,
                "cluster": e.cluster.value if e.cluster else None,
                "user_id": e.user_id,
                "release": e.release,
                "prompt_version": e.prompt_version,
                "time_bucket": e.time_bucket,
            }
            for e in result.events
        ],
        "preference_pairs": [
            {
                "conversation_id": pair.conversation_id,
                "turn_index": pair.turn_index,
                "query": pair.query,
                "losing": pair.losing,
                "winning": pair.winning,
            }
            for pair in result.preference_pairs
        ],
        "gate_inputs": [
            {
                "kind": g.kind.value,
                "eval_metric": g.eval_metric,
                "gate_input": g.gate_input,
                "check_policy": g.check_policy.value,
                "can_trigger_gate": g.can_trigger_gate,
                "event_count": g.event_count,
                "rate_per_conversation": g.rate_per_conversation,
            }
            for g in to_eval_inputs(result)
        ],
        "segmentation": {
            "complete": segments.complete,
            "incomplete_dimensions": list(segments.incomplete_dimensions),
            "by_user": dict(segments.by_user),
            "by_release": dict(segments.by_release),
            "by_prompt_version": dict(segments.by_prompt_version),
            "by_time_bucket": dict(segments.by_time_bucket),
            "by_kind": {
                kind.value: {dim: dict(counts) for dim, counts in per_dim.items()}
                for kind, per_dim in segments.by_kind.items()
            },
            "complaint_clusters": {
                cluster.value: count
                for cluster, count in segments.complaint_clusters.items()
            },
        },
        "audit": {"ok": audit.ok, "findings": list(audit.findings)},
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        for e in result.events:
            print(f"{e.kind.value} {e.conversation_id} turn {e.turn_index}")
        print(f"preference pairs: {len(result.preference_pairs)}")
        for g in to_eval_inputs(result):
            print(
                f"{g.eval_metric}: {g.rate_per_conversation:.4f} "
                f"(count {g.event_count}, policy {g.check_policy.value}, "
                f"gate {g.can_trigger_gate})"
            )
        print(f"segmentation complete: {segments.complete} "
              f"incomplete={list(segments.incomplete_dimensions)}")
        print(f"audit ok: {audit.ok} findings={list(audit.findings)}")
        print(ledger_audit.summary("signals"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    return 0 if audit.ok and segments.complete else 1


def cmd_positional(args: list[str]) -> int:
    """Positional hallucination probe over recorded claims (arena#78).

    Reads a case file {"claims": [...], "decisions": [...]}; a
    separate --decisions file replaces the embedded decision log.
    Exit 0 = run review PASS, 1 = FAIL (a flagged slice has no
    recorded length-policy decision), 2 = UNMEASURED or bad input.
    The per-slice curve is always printed; the aggregate is context
    only and never decides the exit.
    """
    from agenteval_bench.positional_hallucination import (
        RunReviewVerdict,
        analyze_positional,
        decisions_from_json,
        positional_case_from_json,
        render_positional_summary,
        review_run,
    )

    args, claims_path = _flag(args, "--claims")
    args, decisions_path = _flag(args, "--decisions")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    args, strict_ledger = _has(args, "--strict-ledger")
    if args or not claims_path:
        print(
            "Error: positional needs --claims <case.json> "
            "[--decisions <file.json>] [--strict-ledger] "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(claims_path, encoding="utf-8") as f:
            claims, decisions = positional_case_from_json(f.read())
        if decisions_path:
            with open(decisions_path, encoding="utf-8") as f:
                decisions = decisions_from_json(f.read())
    except (OSError, ValueError, TypeError) as e:
        print(f"Error: cannot load positional case: {e}", file=sys.stderr)
        return 2
    try:
        report = analyze_positional(claims)
        review = review_run(report, decisions)
    except (ValueError, TypeError) as e:
        print(f"Error: positional probe refused the case: {e}", file=sys.stderr)
        return 2
    # The positional rate is a printed metric (arena#78): audit it
    # against the ledger. Verification labels carry provenance but no
    # independent hard backup is measured here, so it flags SOFT.
    ledger_audit = audit_measured(
        {"positional_hallucination_rate": report.claim_count > 0}
    )

    def curve_payload(curve):
        return {
            "slice": curve.slice_name,
            "verdict": curve.verdict.value,
            "claims": curve.claim_count,
            "cases": curve.case_count,
            "hallucinations": curve.hallucination_count,
            "overall_rate": curve.overall_rate,
            "mean_output_length_tokens": curve.mean_output_length_tokens,
            "median_output_length_tokens": curve.median_output_length_tokens,
            "max_output_length_tokens": curve.max_output_length_tokens,
            "suggested_cap_tokens": curve.suggested_cap_tokens,
            "tail_minus_head_low": curve.tail_minus_head_low,
            "tail_minus_head_high": curve.tail_minus_head_high,
            "slope_per_unit_position": curve.slope_per_unit_position,
            "head_rate": curve.head_rate,
            "tail_rate": curve.tail_rate,
            "tail_minus_head": curve.tail_minus_head,
            "p_value": curve.p_value,
            "alpha_used": curve.alpha_used,
            "bins": [
                {
                    "lower": b.lower,
                    "upper": b.upper,
                    "claims": b.claims,
                    "hallucinations": b.hallucinations,
                    "rate": b.rate,
                    "wilson_low": b.wilson_low,
                    "wilson_high": b.wilson_high,
                }
                for b in curve.bins
            ],
            "reasons": list(curve.reasons),
        }

    payload = {
        "tool": "agenteval-bench",
        "command": "positional",
        "claims": report.claim_count,
        "cases": report.case_count,
        "report_digest": report.report_digest,
        "policy": {
            "bin_count": report.policy.bin_count,
            "alpha": report.policy.alpha,
            "tail_margin": report.policy.tail_margin,
            "permutation_reps": report.policy.permutation_reps,
            "seed": report.policy.seed,
            "correct_for_slices": report.policy.correct_for_slices,
        },
        "slices": [curve_payload(s) for s in report.slices],
        "aggregate_context_only": curve_payload(report.aggregate),
        "review": {
            "verdict": review.verdict.value,
            "flagged_slices": list(review.flagged_slices),
            "missing_decisions": list(review.missing_decisions),
            "unmeasured_slices": list(review.unmeasured_slices),
            "findings": list(review.findings),
        },
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_positional_summary(report, review))
        print(ledger_audit.summary("positional"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if review.verdict is RunReviewVerdict.FAIL:
        return 1
    if review.verdict is RunReviewVerdict.UNMEASURED:
        return 2
    if strict_ledger and not ledger_audit.all_ok:
        print(
            "refused (ledger gate): --strict-ledger will not pass a "
            "positional review whose rate is flagged in the metric ledger",
            file=sys.stderr,
        )
        return 2
    return 0


def cmd_error_gates(args: list[str]) -> int:
    """Error-class gates and edge-case budgets over a recorded case.

    Reads taxonomy, slice budgets, baseline and candidate runs, and
    reviewed example ids (arena#75). Exit 0 = PASS, 1 = FAIL (a
    class or slice breached its gate, or a high-severity class
    regressed), 2 = UNKNOWN or bad input. Aggregate accuracy is
    printed as dashboard context only; it never decides the exit.
    """
    from agenteval_bench.error_gates import (
        ErrorGateError,
        Verdict,
        case_from_json,
        render_pack_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: error-gates takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            pack = case_from_json(f.read()).run()
    except (OSError, ErrorGateError) as e:
        print(f"Error: cannot run error-gates case: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured(
        {"error_gate_high_severity_share":
         pack.high_severity_error_rate is not None}
    )
    payload = {
        "tool": "agenteval-bench",
        "command": "error-gates",
        "error_gate_high_severity_share": pack.high_severity_error_rate,
        **pack.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_pack_summary(pack))
        if pack.high_severity_error_rate is not None:
            print(
                "error_gate_high_severity_share: "
                f"{pack.high_severity_error_rate:.4f}"
            )
        print(ledger_audit.summary("error-gates"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if pack.verdict is Verdict.PASS:
        return 0
    if pack.verdict is Verdict.FAIL:
        return 1
    return 2


def cmd_scale_separation(args: list[str]) -> int:
    """Scale-separated eval reporting gate over a recorded case.

    Reads a trace, declared per-stratum floors, and a benign
    deformation battery (arena#101). Exit 0 = PASS (every stratum
    green, stability inside its bound), 1 = FAIL (a red stratum
    or an out-of-bound deformation), 2 = UNKNOWN or bad input.
    The positional end-to-end score is printed as context only;
    it never decides the exit.
    """
    from agenteval_bench.scale_separation import (
        ScaleSeparationError,
        ScaleVerdict,
        case_from_json,
        render_gate_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: scale-separation takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            result = case_from_json(f.read()).run()
    except (OSError, UnicodeDecodeError, ScaleSeparationError) as e:
        print(f"Error: cannot run scale-separation case: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured(
        {"scale_max_stratum_diff": result.max_stratum_diff is not None}
    )
    payload = {
        "tool": "agenteval-bench",
        "command": "scale-separation",
        "scale_max_stratum_diff": result.max_stratum_diff,
        **result.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_gate_summary(result))
        if result.max_stratum_diff is not None:
            print(f"scale_max_stratum_diff: {result.max_stratum_diff:.4f}")
        print(ledger_audit.summary("scale-separation"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if result.verdict is ScaleVerdict.PASS:
        return 0
    if result.verdict is ScaleVerdict.FAIL:
        return 1
    return 2


def cmd_cold_start(args: list[str]) -> int:
    """Cold-start contamination gate over a recorded run (arena#104).

    Reads a recorded run manifest with per-case serving states.
    Exit 0 = PASS (manifest recomputes from the records and a
    headline mean exists), 1 = FAIL (valid manifest, but every
    case was quarantined so there is no headline to gate on),
    2 = bad input, including a manifest whose quarantined cases
    were scored into the headline. The cold stratum is printed
    beside the headline, never blended into it.
    """
    from agenteval_bench.cold_start import (
        ColdStartError,
        render_gate_summary,
        run_from_json,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: cold-start takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            run = run_from_json(f.read())
    except (OSError, UnicodeDecodeError, ColdStartError) as e:
        print(f"Error: cannot run cold-start case: {e}", file=sys.stderr)
        return 2
    if not run.records:
        print("Error: cold-start case has no records", file=sys.stderr)
        return 2
    ledger_audit = audit_measured({"cold_start_quarantine_share": True})
    payload = {
        "tool": "agenteval-bench",
        "command": "cold-start",
        "cold_start_quarantine_share": (
            run.manifest.quarantine_count / len(run.records)
        ),
        **run.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_gate_summary(run))
        share = run.manifest.quarantine_count / len(run.records)
        print(f"cold_start_quarantine_share: {share:.4f}")
        print(ledger_audit.summary("cold-start"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    return 0 if run.headline_mean is not None else 1

def cmd_tail_ratio(args: list[str]) -> int:
    """Tail-ratio gate over a recorded latency set (arena#107).

    Exit 0 = PASS, 1 = FAIL (P99 SLA or tail-ratio bound breached,
    or a baseline comparison classified REGRESSION), 2 = UNKNOWN
    (too few samples to read a P99) or bad input, including a
    reported mean without percentiles. The mean is printed beside
    the percentiles; it never decides.
    """
    from agenteval_bench.tail_ratio import (
        MAX_INPUT_CHARS,
        ComparisonClass,
        TailRatioError,
        TailVerdict,
        case_from_json,
        compare_tail_gate,
        evaluate_tail_gate,
        render_gate_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: tail-ratio takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            # Bounded read: the size cap must apply before the
            # file is in memory, not after.
            case = case_from_json(f.read(MAX_INPUT_CHARS + 1))
    except (OSError, UnicodeDecodeError, TailRatioError) as e:
        print(f"Error: cannot run tail-ratio case: {e}", file=sys.stderr)
        return 2
    try:
        result = evaluate_tail_gate(case.records, case.policy)
        comparison = None
        if case.baseline_records is not None:
            comparison = compare_tail_gate(
                case.baseline_records, case.records, case.policy
            )
    except TailRatioError as e:
        print(f"Error: cannot run tail-ratio case: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured({"tail_ratio_p99_p50": True})
    payload = {
        "tool": "agenteval-bench",
        "command": "tail-ratio",
        "tail_ratio_p99_p50": result.summary.tail_ratio,
        **result.to_dict(),
        "comparison": comparison.to_dict() if comparison else None,
        "reported_validated": case.reported is not None,
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_gate_summary(result))
        if comparison is not None:
            base = comparison.baseline.summary
            cand = comparison.candidate.summary
            print(
                f"comparison: {comparison.classification.value} "
                f"mean_delta_ms={comparison.mean_delta_ms:.4f} "
                f"baseline_p99_ms={base.p99_ms:.4f} "
                f"candidate_p99_ms={cand.p99_ms:.4f} "
                f"baseline_tail_ratio={base.tail_ratio:.4f} "
                f"candidate_tail_ratio={cand.tail_ratio:.4f}"
            )
        print(ledger_audit.summary("tail-ratio"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            # A failed report write never masks an established FAIL.
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            if result.verdict is TailVerdict.FAIL:
                return 1
            return 2
        if not as_json:
            print(f"Report: {out}")
    if result.verdict is TailVerdict.UNKNOWN:
        return 2
    if result.verdict is TailVerdict.FAIL:
        return 1
    if comparison is not None and (
        comparison.classification is ComparisonClass.REGRESSION
    ):
        return 1
    return 0


def cmd_dream(args: list[str]) -> int:
    """Dream-state replay over sampled historical answers (arena#71).

    Exit 0 = CLOSED (every diff classified, systemic causes shared),
    1 = OPEN (findings named), 2 = UNMEASURED or bad input.
    """
    from agenteval_bench.dream_replay import (
        DreamVerdict,
        audit_dream,
        dream_case_from_json,
        run_dream_case,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    args, strict_ledger = _has(args, "--strict-ledger")
    if args or not case_path:
        print(
            "Error: dream needs --case <file.json> [--json] "
            "[--out report.json] [--strict-ledger]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            case = dream_case_from_json(f.read())
        report = run_dream_case(case)
    except (OSError, ValueError, TypeError) as e:
        print(f"Error: cannot run dream replay {case_path}: {e}", file=sys.stderr)
        return 2
    audit = audit_dream(case, report)
    ledger_audit = audit_measured(
        {"dream_disagreement_rate": report.disagreement_rate is not None}
    )
    payload = {
        "tool": "agenteval-bench",
        "command": "dream",
        "verdict": report.verdict.value,
        "population_size": report.population_size,
        "sampled_ids": list(report.sampled_ids),
        "census": report.census,
        "disagreements": report.disagreements,
        "recompute_failures": report.recompute_failures,
        "dream_disagreement_rate": report.disagreement_rate,
        "systemic_causes": list(report.systemic_causes),
        "population_digest": report.population_digest,
        "plan_digest": report.plan_digest,
        "unclassified_ids": list(report.unclassified_ids),
        "diffs": [
            {
                "answer_id": d.answer_id,
                "agent_id": d.agent_id,
                "agreed": d.agreed,
                "kind": d.classification.kind.value if d.classification else None,
                "cause_key": (
                    d.classification.cause_key if d.classification else None
                ),
                "recompute_error": d.recompute_error,
            }
            for d in report.diffs
        ],
        "findings": list(report.findings),
        "audit": {"ok": audit.ok, "findings": list(audit.findings)},
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(
            f"dream replay: {report.verdict.value} sampled={report.sampled} "
            f"of population={report.population_size} census={report.census}"
        )
        for d in report.diffs:
            kind = d.classification.kind.value if d.classification else "-"
            cause = d.classification.cause_key if d.classification else "-"
            print(
                f"{d.answer_id} agent={d.agent_id} agreed={d.agreed} "
                f"kind={kind} cause={cause}"
            )
        print(f"systemic causes: {list(report.systemic_causes)}")
        if report.disagreement_rate is not None:
            print(
                f"dream_disagreement_rate: {report.disagreement_rate:.4f} "
                f"(disagreements {report.disagreements}, "
                f"recomputed {report.sampled - report.recompute_failures}, "
                f"recompute failures {report.recompute_failures})"
            )
        for finding in report.findings:
            print(f"finding: {finding}")
        print(f"audit ok: {audit.ok} findings={list(audit.findings)}")
        print(
            "note: classifications and evidence are self-attested; "
            "typed means shape-checked, not verified"
        )
        print(ledger_audit.summary("dream"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if strict_ledger and not ledger_audit.all_ok:
        return 2
    if not audit.ok:
        return 1
    if report.verdict is DreamVerdict.CLOSED:
        return 0
    return 1 if report.verdict is DreamVerdict.OPEN else 2



def cmd_replay(args: list[str]) -> int:
    """Verify a replay log is bit-exact: re-run and byte-compare."""
    args, log_path = _flag(args, "--log")
    args, suite_path = _flag(args, "--suite")
    args, check = _has(args, "--check")
    if not log_path or not suite_path:
        print("Error: replay needs --log <file> --suite <file> [--check]", file=sys.stderr)
        return 1
    with open(log_path, encoding="utf-8") as f:
        original_bytes = f.read()
    try:
        expected = ReplayLog.from_json(original_bytes)
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"Error: invalid replay log: {e}", file=sys.stderr)
        return 1

    suite, recorded, _missing, digest = _load_suite_for_replay(suite_path)
    if digest != expected.digest:
        print(f"Error: suite digest mismatch: suite is {digest}, log was {expected.digest}",
              file=sys.stderr)
        return 1
    result, outputs = _run_suite(suite, recorded, expected.seed)
    actual = _build_log(suite, suite_path, digest, result, outputs, expected.seed)

    if not check:
        actual.write(log_path)
        print(f"Replayed {len(actual.cases)} cases (seed={expected.seed}) -> {log_path}")
        return 0

    problems = find_mismatches(expected, actual)
    if problems:
        print(f"Replay NOT bit-exact ({len(problems)} mismatch(es)):")
        for p in problems[:10]:
            print(f"  - {p}")
        return 1
    if actual.to_json() != original_bytes:
        print("Replay NOT bit-exact: canonical bytes differ.")
        return 1
    print(f"Replay bit-exact: {len(actual.cases)} cases, seed={expected.seed}, "
          f"digest={expected.digest[:19]}...")
    return 0


def _validated_record(report, repo_digest: str) -> dict:
    """One ``all_validated.jsonl`` record for a validated report.

    Pure and importable for tests. The instance_id uses the single canonical
    formula (bugsmith.curate.instance_id) — the same one
    BenchmarkInstance.from_dict enforces — so the jsonl joins mechanically
    with the curated instance JSONs via instance_id, strategy, and patch_sha.
    """
    from bugsmith.curate import instance_id

    record = report.candidate.record
    return {
        "instance_id": instance_id(report, repo_digest),
        "strategy": record.strategy.value,
        "seed": record.seed,
        "target_file": record.target_file,
        "patch_sha": report.candidate.patch_sha,
        "fail_to_pass": list(report.fail_to_pass),
        "pass_to_pass": list(report.pass_to_pass),
    }


def cmd_bugsmith(args: list[str]) -> int:
    """Run the SWE-smith bug-injection pipeline (agenteval-bench#37).

    generate -> validate (inside Docker unless --local) -> curate, writing
    validated instances + a manifest to --out. Exit 0 only if at least one
    valid instance survives validation.
    """
    import tempfile
    from pathlib import Path

    from bugsmith.buggen import PRMirrorGenerator, ProceduralBugGenerator
    from bugsmith.curate import select_subset
    from bugsmith.harness import DockerRunner, LocalRunner, baseline, validate
    from bugsmith.images import build_image, repo_digest
    from bugsmith.types import BugCandidate, BugsmithError, CurationConfig

    args, repo_s = _flag(args, "--repo")
    args, config_s = _flag(args, "--config")
    args, out_s = _flag(args, "--out")
    args, count_s = _flag(args, "--procedural", "8")
    args, seed_s = _flag(args, "--seed", str(DEFAULT_SEED))
    args, local = _has(args, "--local")
    # --pr-mirror <patch>:<pr-ref>, repeatable
    pr_mirrors: list[str] = []
    rest: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--pr-mirror" and i + 1 < len(args):
            pr_mirrors.append(args[i + 1])
            i += 2
        else:
            rest.append(args[i])
            i += 1
    args = rest

    if not repo_s or not out_s:
        print("Error: bugsmith needs --repo <dir> --out <dir>", file=sys.stderr)
        return 1
    repo = Path(repo_s)
    if not repo.is_dir():
        print(f"Error: repo not found: {repo_s}", file=sys.stderr)
        return 1
    try:
        count = int(count_s or "8")
        seed = int(seed_s or str(DEFAULT_SEED))
        if count < 1:
            raise ValueError("count >= 1")
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    try:
        config = CurationConfig(**json.loads(config_s)) if config_s else CurationConfig(seed=seed)
    except (ValueError, TypeError, json.JSONDecodeError, BugsmithError) as e:
        print(f"Error: invalid --config: {e}", file=sys.stderr)
        return 1

    try:
        with tempfile.TemporaryDirectory(prefix="bugsmith-") as tmp:
            work_dir = Path(tmp)
            if local:
                runner: DockerRunner | LocalRunner = LocalRunner()
                digest = repo_digest(repo)
            else:
                image = build_image(repo, work_dir)
                runner = DockerRunner(image)
                digest = image.repo_digest
            passed = baseline(repo, runner, work_dir)
            print(f"baseline: {len(passed)} tests passing")

            candidates: list[BugCandidate] = ProceduralBugGenerator(seed).generate(repo, count)
            for spec in pr_mirrors:
                patch_path, _, pr_ref = spec.partition(":")
                if not patch_path or not pr_ref:
                    print(f"Error: --pr-mirror needs <patch>:<pr-ref>, got {spec!r}",
                          file=sys.stderr)
                    return 1
                try:
                    patch = Path(patch_path).read_text(encoding="utf-8")
                except OSError as e:
                    print(f"Error: cannot read --pr-mirror patch {patch_path!r}: {e}",
                          file=sys.stderr)
                    return 1
                candidates.extend(
                    PRMirrorGenerator(pr_ref=pr_ref).generate(patch, ["mirrored"])
                )
            reports = []
            for c in candidates:
                try:
                    reports.append(validate(c, repo, runner, work_dir, passed))
                except BugsmithError as e:
                    # One bad candidate (e.g. a stale --pr-mirror patch) must
                    # not discard the good ones.
                    print(f"Warning: skipping unvalidatable candidate "
                          f"({c.record.site_description}): {e}", file=sys.stderr)
            valid = [r for r in reports if r.is_valid_instance]
            print(f"validated: {len(valid)}/{len(reports)} instances break >= 1 test")
            # Every metric this report prints lists its assumptions
            # (arena#56): the validated share is the one proportion
            # this command reports; the baseline/curated counts are
            # pipeline bookkeeping, components of it.
            bugsmith_audit = audit_measured({"validated_share": True})
            print(bugsmith_audit.summary("bugsmith"))
            subset = select_subset(config, reports, digest)
            print(f"curated: {len(subset)} instances")

            out = Path(out_s)
            out.mkdir(parents=True, exist_ok=True)
            for inst in subset:
                (out / f"{inst.instance_id}.json").write_text(
                    json.dumps(inst.to_dict(), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            # The full validated set stays auditable: curation filtering
            # must be reproducible from these records + the config below.
            # instance_id uses the single canonical formula from
            # bugsmith.curate.instance_id (same one from_dict enforces).
            with (out / "all_validated.jsonl").open("w", encoding="utf-8") as f:
                for r in valid:
                    f.write(json.dumps(_validated_record(r, digest),
                                       sort_keys=True) + "\n")
            manifest = {
                "tool": "agenteval-bench",
                "command": "bugsmith",
                "seed": seed,
                "procedural_count": count,
                "pr_mirror_specs": pr_mirrors,
                "curation_config": {
                    "seed": config.seed,
                    "fail_to_pass_min": config.fail_to_pass_min,
                    "fail_to_pass_max": config.fail_to_pass_max,
                    "max_instances": config.max_instances,
                    "strategy_quota": dict(config.strategy_quota),
                },
                "repo_digest": digest,
                "baseline_tests": len(passed),
                "candidates": len(candidates),
                "valid_instances": len(valid),
                "curated": [i.instance_id for i in subset],
                "metric_ledger": bugsmith_audit.to_dict(),
            }
            (out / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(f"wrote {len(subset)} instances + manifest -> {out}")
            if not subset:
                print("No curated instances: nothing to benchmark.", file=sys.stderr)
                return 1
            return 0
    except BugsmithError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def cmd_dispatch_simulate(args: list[str]) -> int:
    """Pre-deployment dispatch simulation (arena#76).

    Cluster a representative task sample at k = actor count in at
    least two embedding views; block deployment readiness when the
    top quartile of actors would take more than the threshold share
    (default 50%) or any actor starves below half its fair share.
    Exit 0 READY, 1 BLOCKED, 2 bad input.
    """
    from agenteval_bench.dispatch_simulation import (
        DEFAULT_RESTARTS,
        DEFAULT_SEED,
        DEFAULT_THRESHOLD,
        DispatchInputError,
        DispatchPolicy,
        parse_sample,
        simulate,
    )

    args, actors_s = _flag(args, "--actors")
    args, sample_path = _flag(args, "--sample")
    args, threshold_s = _flag(args, "--threshold", str(DEFAULT_THRESHOLD))
    args, seed_s = _flag(args, "--seed", str(DEFAULT_SEED))
    args, restarts_s = _flag(args, "--restarts", str(DEFAULT_RESTARTS))
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args:
        print(f"Error: unknown dispatch-simulate arguments: {' '.join(args)}",
              file=sys.stderr)
        return 2
    if not actors_s or not sample_path:
        print("Error: dispatch-simulate needs --actors N --sample S",
              file=sys.stderr)
        return 2
    try:
        policy = DispatchPolicy(
            actors=int(actors_s),
            threshold=float(threshold_s or DEFAULT_THRESHOLD),
            seed=int(seed_s or DEFAULT_SEED),
            restarts=int(restarts_s or DEFAULT_RESTARTS),
        )
    except (ValueError, DispatchInputError) as e:
        print(f"Error: bad dispatch-simulate policy: {e}", file=sys.stderr)
        return 2
    try:
        with open(sample_path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"Error: cannot read --sample file: {e}", file=sys.stderr)
        return 2
    try:
        report = simulate(parse_sample(raw), policy)
    except DispatchInputError as e:
        print(f"Error: unusable dispatch sample: {e}", file=sys.stderr)
        return 2
    worst_share = max(view.top_ceiling_share for view in report.views)
    ledger_audit = audit_measured({"dispatch_top_ceiling_share": True})
    doc = {
        **report.to_dict(),
        "dispatch_top_ceiling_share": worst_share,
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                json.dump(doc, f, indent=2, sort_keys=True)
                f.write("\n")
        except OSError as e:
            print(f"Error: cannot write --out file: {e}", file=sys.stderr)
            return 2
    if as_json:
        print(json.dumps(doc, indent=2, sort_keys=True))
    else:
        print(f"Dispatch simulation: {report.sample_size} tasks, "
              f"{report.actors} actors, threshold {report.threshold:.0%} "
              f"on the top {report.top_ceiling_count}")
        for view in report.views:
            sizes = ", ".join(
                str(s) for s in sorted(view.cluster_sizes, reverse=True)
            )
            print(f"  view {view.name} (dim {view.dimension}): "
                  f"clusters [{sizes}] "
                  f"top-ceiling {view.top_ceiling_share:.1%} "
                  f"concentration {view.concentration_index:.3f} "
                  f"-> {view.verdict}")
        print(f"  disagreement: {report.disagreement_detail}")
        for reason in report.reasons:
            print(f"  reason: {reason}")
        print(f"dispatch_top_ceiling_share: {worst_share:.4f}")
        print(ledger_audit.summary("dispatch-simulate"))
        print(f"verdict: {report.verdict}")
        if out:
            print(f"Report written to {out}; record it in a benchmark "
                  "snapshot with: snapshot publish --release-evidence "
                  f"{out}")
    return 0 if report.verdict == "READY" else 1


def cmd_ladder(args: list[str]) -> int:
    """Inference-ladder failure attribution over recorded runs (arena#79).

    Attribute every failed run to its first failing ladder rung
    (input validation, action selection, step execution, recovery,
    loop detection, task completion, safety, latency/cost) and
    report the failure distribution beside the success rate.
    Exit 0 PASS, 1 FAIL, 2 UNMEASURED or bad input.
    """
    from agenteval_bench.inference_ladder import (
        DEFAULT_LOOP_THRESHOLD,
        LadderInputError,
        LadderPolicy,
        attribute_runs,
        ladder_case_from_json,
        render_ladder_summary,
    )

    args, case_path = _flag(args, "--case")
    args, threshold_s = _flag(
        args, "--loop-threshold", str(DEFAULT_LOOP_THRESHOLD)
    )
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: ladder takes --case <file.json> "
            "[--loop-threshold N] [--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        policy = LadderPolicy(loop_threshold=int(threshold_s or 0))
    except (ValueError, LadderInputError) as e:
        print(f"Error: bad ladder policy: {e}", file=sys.stderr)
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            report = attribute_runs(ladder_case_from_json(f.read()), policy)
    except (OSError, LadderInputError) as e:
        print(f"Error: cannot run ladder case: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured({"ladder_task_success_rate": True})
    payload = {
        "tool": "agenteval-bench",
        "command": "ladder",
        "ladder_task_success_rate": report.success_rate,
        **report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_ladder_summary(report))
        print(f"ladder_task_success_rate: {report.success_rate:.4f}")
        print(ledger_audit.summary("ladder"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.verdict == "PASS":
        return 0
    if report.verdict == "FAIL":
        return 1
    return 2


def cmd_snapshot(args: list[str]) -> int:
    """Immutable benchmark snapshots: publish / verify / list / check.

    publish: freeze a YAML suite as a new immutable version. The baseline is
    a real recorded run (recorded `output` fields, like `run`), pinned into
    the version manifest for the release gate.
    """
    from agenteval_bench.snapshots import SnapshotError, SnapshotStore

    if not args or args[0] in ("--help", "-h"):
        print("Usage: agenteval-bench snapshot publish --suite <file> --store <dir>")
        print("                                --version <id> --owner <name> --why <text>")
        print("                                [--prev <id>] [--changed <text>] [--cadence <text>]")
        print("                                [--regression-set <text>] [--feedback-loop <text>]")
        print("                                [--promotions <file.json>] [--agent <name>] [--seed 42]")
        print("         (baseline is pinned from the suite's recorded `output` fields, like `run`)")
        print("       agenteval-bench snapshot show --store <dir> --suite <name> --version <id>")
        print("       agenteval-bench snapshot verify --store <dir> --suite <name> --version <id>")
        print("       agenteval-bench snapshot list --store <dir> [--suite <name>]")
        print("       agenteval-bench snapshot check --store <dir>")
        print("       agenteval-bench snapshot repair --store <dir> --reason <text>")
        print("         (re-journal crash-orphaned versions after out-of-band verification)")
        print("       agenteval-bench snapshot compare --store <dir> --suite <name> --version <id>")
        print("                                --candidate-outputs <file.json>")
        print("                                [--candidate-name <name>] [--min-pass-rate <x>]")
        print("                                [--seed 42]")
        print("         (default seed = the version's pinned baseline seed;")
        print("          exit 0 = GATE_PASS, exit 2 = GATE_FAIL: releases gate on this comparison)")
        return 0

    sub, rest = args[0], args[1:]
    if sub == "publish":
        return _snapshot_publish(rest)
    if sub == "show":
        rest, store_s = _flag(rest, "--store")
        rest, suite_name = _flag(rest, "--suite")
        rest, version_id = _flag(rest, "--version")
        if not store_s or not suite_name or not version_id:
            print("Error: show needs --store <dir> --suite <name> --version <id>",
                  file=sys.stderr)
            return 2
        try:
            version, suite = SnapshotStore(store_s).load(suite_name, version_id)
        except SnapshotError as e:
            print(f"CORRUPTED: {e}", file=sys.stderr)
            return 1
        meta = version.meta
        base = version.baseline
        print(f"{version.suite_name}/{version.version_id}  digest={version.digest}")
        print(f"created: {version.created_at}  prev: {version.prev_version_id}")
        print(f"owner: {meta.owner}")
        print(f"why: {meta.why}")
        if meta.changed_from_prev and version.prev_version_id:
            print(f"changed from {version.prev_version_id}: {meta.changed_from_prev}")
        elif not version.prev_version_id:
            print("initial version (no predecessor)")
        if meta.cadence:
            print(f"update cadence: {meta.cadence}")
        if meta.regression_set:
            print(f"regression set: {meta.regression_set}")
        if meta.feedback_loop:
            print(f"feedback loop: {meta.feedback_loop}")
        print(f"cases: {len(suite.cases)}  "
              f"baseline: pass_rate {base.pass_rate:.1%} (agent={base.agent}, seed={base.seed})")
        if version.promotions:
            print(f"promotions ({len(version.promotions)}):")
            for p in version.promotions:
                print(f"  - {p.get('promoted_case_id')} "
                      f"<- {p.get('kind')}:{p.get('failure_id')} "
                      f"(prior_score={p.get('prior_score')})")
        if version.release_evidence:
            print(f"release evidence ({len(version.release_evidence)}):")
            for record in version.release_evidence:
                verdict = record.get("verdict", "")
                print(f"  - {record.get('kind')}"
                      + (f" verdict={verdict}" if verdict else ""))
        # Every metric this report prints lists its assumptions
        # (arena#56): the baseline pass_rate, plus the prior scores
        # printed as promotion provenance, derived from the version
        # object actually printed.
        reported = {"pass_rate": True}
        if version.promotions:
            reported["prior_score"] = True
        print(audit_measured(reported).summary("snapshot show"))
        return 0
    if sub == "compare":
        return _snapshot_compare(rest)
    if sub == "verify":
        rest, store_s = _flag(rest, "--store")
        rest, suite_name = _flag(rest, "--suite")
        rest, version_id = _flag(rest, "--version")
        if not store_s or not suite_name or not version_id:
            print("Error: verify needs --store <dir> --suite <name> --version <id>",
                  file=sys.stderr)
            return 2
        try:
            SnapshotStore(store_s).verify(suite_name, version_id)
        except SnapshotError as e:
            print(f"CORRUPTED: {e}", file=sys.stderr)
            return 1
        print(f"OK: {suite_name}/{version_id} hash-verified")
        return 0
    if sub == "list":
        rest, store_s = _flag(rest, "--store")
        rest, suite_name = _flag(rest, "--suite")
        if not store_s:
            print("Error: list needs --store <dir>", file=sys.stderr)
            return 2
        store = SnapshotStore(store_s)
        if suite_name:
            for v in store.list_versions(suite_name):
                print(f"{suite_name}/{v}")
        else:
            root = store.root
            if root.is_dir():
                for sdir in sorted(p for p in root.iterdir()
                                   if p.is_dir() and not p.name.startswith(".")):
                    for v in store.list_versions(sdir.name):
                        print(f"{sdir.name}/{v}")
        return 0
    if sub == "check":
        rest, store_s = _flag(rest, "--store")
        if not store_s:
            print("Error: check needs --store <dir>", file=sys.stderr)
            return 2
        problems = SnapshotStore(store_s).verify_all()
        if problems:
            print(f"CORRUPTED: {len(problems)} version(s) failed verification:")
            for p in problems:
                print(f"  - {p}")
            return 1
        print("OK: all published versions hash-verified")
        return 0
    if sub == "repair":
        rest, store_s = _flag(rest, "--store")
        rest, reason = _flag(rest, "--reason")
        if not store_s or not reason:
            print("Error: repair needs --store <dir> --reason <text>", file=sys.stderr)
            return 2
        try:
            repaired = SnapshotStore(store_s).repair_journal(reason)
        except SnapshotError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        if repaired:
            print(f"Repaired {len(repaired)} version(s) (journaled as snapshot-repair):")
            for v in repaired:
                print(f"  - {v}")
        else:
            print("Nothing to repair: every published version is journaled.")
        return 0
    print(f"Error: unknown snapshot subcommand: {sub}", file=sys.stderr)
    return 2


def _snapshot_publish(args: list[str]) -> int:
    from agenteval_bench.regression import PromotionRecord
    from agenteval_bench.snapshots import (
        SnapshotError,
        SnapshotStore,
        VersionMeta,
        baseline_from_run,
    )

    args, suite_path = _flag(args, "--suite")
    args, store_s = _flag(args, "--store")
    args, version_id = _flag(args, "--version")
    args, owner = _flag(args, "--owner")
    args, why = _flag(args, "--why")
    args, prev = _flag(args, "--prev")
    args, changed = _flag(args, "--changed", "")
    args, cadence = _flag(args, "--cadence", "")
    args, regset = _flag(args, "--regression-set", "")
    args, feedback = _flag(args, "--feedback-loop", "")
    args, agent = _flag(args, "--agent", "recorded")
    args, seed_s = _flag(args, "--seed", str(DEFAULT_SEED))
    args, promotions_path = _flag(args, "--promotions")
    evidence_paths: list[str] = []
    while "--release-evidence" in args:
        args, evidence_path = _flag(args, "--release-evidence")
        if not evidence_path:
            break
        evidence_paths.append(evidence_path)
    if args:
        print(f"Error: unknown snapshot publish arguments: {' '.join(args)}",
              file=sys.stderr)
        return 2

    missing = [n for n, v in (("--suite", suite_path), ("--store", store_s),
                              ("--version", version_id), ("--owner", owner),
                              ("--why", why)) if not v]
    if missing:
        print(f"Error: snapshot publish needs {' '.join(missing)}", file=sys.stderr)
        return 2
    try:
        seed = int(seed_s or str(DEFAULT_SEED))
    except ValueError:
        print(f"Error: --seed must be an integer, got {seed_s}", file=sys.stderr)
        return 2

    try:
        promotions: list[dict] = []
        if promotions_path:
            try:
                with open(promotions_path, encoding="utf-8") as f:
                    raw_promotions = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                print(f"Error: cannot read --promotions file: {e}", file=sys.stderr)
                return 2
            if not isinstance(raw_promotions, list):
                print("Error: --promotions file must be a JSON list of promotion records",
                      file=sys.stderr)
                return 2
            try:
                promotions = [PromotionRecord.from_dict(p).to_dict()
                              for p in raw_promotions]
            except (ValueError, TypeError, KeyError) as e:
                print(f"Error: invalid promotion record: {e}", file=sys.stderr)
                return 2
        release_evidence: list[dict] = []
        for evidence_path in evidence_paths:
            try:
                with open(evidence_path, encoding="utf-8") as f:
                    record = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                print(f"Error: cannot read --release-evidence file: {e}",
                      file=sys.stderr)
                return 2
            if not isinstance(record, dict) or not record.get("kind"):
                print("Error: --release-evidence file must be a JSON object "
                      "with a non-empty 'kind'", file=sys.stderr)
                return 2
            if record.get("kind") == "dispatch-simulation":
                # A dispatch report entering release evidence is
                # re-derived from its own distributions; a hand-edited
                # verdict cannot be recorded as readiness (arena#76).
                from agenteval_bench.dispatch_simulation import (
                    DispatchInputError,
                    validate_dispatch_report,
                )

                try:
                    validate_dispatch_report(record)
                except DispatchInputError as e:
                    print(f"Error: invalid dispatch-simulation evidence: {e}",
                          file=sys.stderr)
                    return 2
            release_evidence.append(record)
        suite, recorded, missing, _digest = _load_suite_for_replay(suite_path)
        if _has_triple_regime_recordings(suite):
            # Publishing would silently freeze the clean recording
            # only (the snapshot form carries no triple-regime
            # gate), so a triple suite published here could later
            # be released by `snapshot compare` on clean alone.
            return _refuse_triple_regime_suite("snapshot publish", 2)
        result, _outputs = _run_suite(suite, recorded, seed)
        if missing:
            print(f"Note: {len(missing)} case(s) had no recorded output and were skipped.")
        scored = result.passed + result.failed
        if scored == 0:
            print("Error: no cases scored — the suite has no recorded `output` fields, "
                  "so no baseline can be pinned. Publish needs a replayable suite "
                  "(see `run --replay-log`).", file=sys.stderr)
            return 2
        baseline = baseline_from_run(result, seed=seed, agent=agent or "recorded")
        version = SnapshotStore(store_s).publish(
            suite,
            version_id,
            VersionMeta(
                owner=owner or "",
                why=why or "",
                changed_from_prev=changed or "",
                cadence=cadence or "",
                regression_set=regset or "",
                feedback_loop=feedback or "",
            ),
            baseline,
            prev_version_id=prev,
            promotions=promotions,
            release_evidence=release_evidence,
        )
    except SnapshotError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"Error: storage failure during publish: {e}", file=sys.stderr)
        return 1
    print(f"Published {suite.name}/{version.version_id} digest={version.digest}")
    print(f"Baseline: pass_rate {version.baseline.pass_rate:.1%} "
          f"(agent={version.baseline.agent}, seed={seed})")
    # Every metric this report prints lists its assumptions (arena#56):
    # the baseline pass_rate, derived from the version just published.
    print(audit_measured({"pass_rate": True}).summary("snapshot publish"))
    if promotions:
        print(f"Promotions recorded: {len(promotions)}")
    if release_evidence:
        kinds = ", ".join(str(r.get("kind")) for r in release_evidence)
        print(f"Release evidence recorded: {len(release_evidence)} ({kinds})")
    return 0


def _snapshot_compare(args: list[str]) -> int:
    """Replay a candidate's recorded outputs against a frozen version and gate.

    Exit 0 = GATE_PASS (release), exit 2 = GATE_FAIL (block), exit 1/2 = usage
    or corruption errors — same convention as `run --ci`.
    """
    from agenteval_bench.regression import compare_against_frozen
    from agenteval_bench.snapshots import SnapshotError, SnapshotStore

    args, store_s = _flag(args, "--store")
    args, suite_name = _flag(args, "--suite")
    args, version_id = _flag(args, "--version")
    args, cand_path = _flag(args, "--candidate-outputs")
    args, cand_name = _flag(args, "--candidate-name", "candidate")
    args, threshold_s = _flag(args, "--min-pass-rate")
    args, seed_s = _flag(args, "--seed")  # None -> version's pinned baseline seed

    missing = [n for n, v in (("--store", store_s), ("--suite", suite_name),
                              ("--version", version_id),
                              ("--candidate-outputs", cand_path)) if not v]
    if missing:
        print(f"Error: snapshot compare needs {' '.join(missing)}", file=sys.stderr)
        return 2
    try:
        with open(cand_path or "", encoding="utf-8") as f:
            candidate_outputs = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"Error: cannot read --candidate-outputs file: {e}", file=sys.stderr)
        return 2
    if not isinstance(candidate_outputs, dict) or not all(
        isinstance(k, str) and isinstance(v, str)
        for k, v in candidate_outputs.items()
    ):
        print("Error: --candidate-outputs must be a JSON object mapping "
              "case_id -> output string", file=sys.stderr)
        return 2
    try:
        threshold = float(threshold_s) if threshold_s is not None else None
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            raise ValueError("out of range")
    except ValueError:
        print(f"Error: --min-pass-rate must be between 0.0 and 1.0, got {threshold_s}",
              file=sys.stderr)
        return 2
    try:
        seed = int(seed_s) if seed_s is not None else None
    except ValueError:
        print(f"Error: --seed must be an integer, got {seed_s}", file=sys.stderr)
        return 2

    try:
        _version, suite = SnapshotStore(store_s or "").load(
            suite_name or "", version_id or "")
    except SnapshotError as e:
        print(f"CORRUPTED: {e}", file=sys.stderr)
        return 1

    if _has_triple_regime_recordings(suite):
        # The frozen suite carries triple-regime recordings, so a
        # clean-only candidate comparison would release it on the
        # clean regime alone. Exit 2 is the gate-fail code: the
        # release is blocked, not granted.
        return _refuse_triple_regime_suite("snapshot compare", 2)

    replay_ids = iter([c.id for c in suite.cases if not c.skip])
    ordered_ids = [c.id for c in suite.cases if not c.skip]
    missing_ids: list[str] = []
    called_ids: list[str] = []

    def candidate_fn(_input: str) -> str:
        # The engine calls the agent fn once per non-skipped case, in case
        # order (EvalRunner.run contract). Attribution is by call order;
        # any divergence fails LOUDLY below, never silently misattributed.
        try:
            cid = next(replay_ids)
        except StopIteration:
            raise SnapshotError(
                "candidate agent_fn called more times than the frozen suite "
                "has cases — attribution would be silent misattribution"
            ) from None
        called_ids.append(cid)
        if cid not in candidate_outputs:
            missing_ids.append(cid)
            return ""
        return candidate_outputs[cid]

    # compare_against_frozen hash-verifies the frozen set on load and runs
    # the candidate through the same EvalRunner + seed as the baseline.
    store = SnapshotStore(store_s or "")
    try:
        report = compare_against_frozen(
            store,
            suite_name or "",
            version_id or "",
            candidate_fn,
            seed=seed,
            min_pass_rate=threshold,
            candidate_agent=cand_name or "candidate",
        )
    except SnapshotError as e:
        print(f"CORRUPTED: {e}", file=sys.stderr)
        return 1

    if called_ids != ordered_ids:
        print("Error: candidate output attribution mismatch — the engine's agent_fn "
              "call order diverged from frozen case order; refusing to score.",
              file=sys.stderr)
        return 1

    print(f"Regression gate: {suite_name}/{version_id} "
          f"(digest={report.digest[:19]}...) vs candidate '{report.candidate_agent}' "
          f"(seed={report.seed})")
    print(f"baseline pass_rate {report.baseline_pass_rate:.1%} -> "
          f"candidate {report.candidate_pass_rate:.1%}")
    # Every metric this report prints lists its assumptions (arena#56):
    # the baseline and candidate pass rates, derived from the
    # comparison report actually printed. The gate verdict rests on
    # them, so they are never shown without their assumptions.
    print(audit_measured({"pass_rate": True}).summary("snapshot compare"))
    if missing_ids:
        print(f"Note: {len(missing_ids)} case(s) had no candidate output and scored 0 "
              f"({', '.join(missing_ids[:5])}{'...' if len(missing_ids) > 5 else ''}).")
    for d in report.case_deltas:
        mark = "REGRESSED" if d.case_id in report.regressed_cases else "ok"
        if d.candidate_score != d.baseline_score:
            print(f"  {d.case_id}: {d.baseline_score:.2f} -> {d.candidate_score:.2f} [{mark}]")
    print(f"verdict: {report.verdict}")
    for reason in report.reasons:
        print(f"  reason: {reason}")
    return 0 if report.verdict == "GATE_PASS" else 2


def cmd_tiered(args: list[str]) -> int:
    """Run the tiered eval pipeline (arena#39): gate -> smoke -> expanded -> nightly.

    ``--phase <name>`` runs that phase and every earlier one (each phase's
    entry criterion is that all earlier phases passed); ``all`` runs
    everything. Exit 0 = all run phases passed; exit 2 = a phase failed;
    exit 1 = usage error.
    """
    from agenteval_bench.tiered import (
        DEFAULT_MIN_COVERAGE,
        DEFAULT_MIN_MUTATION_SCORE,
        DEFAULT_MUTANTS,
        TieredError,
        run_pipeline,
    )
    from agenteval_bench.tiered import DEFAULT_SEED as TIERED_SEED

    args, phase = _flag(args, "--phase", "all")
    args, mutants_s = _flag(args, "--mutants", str(DEFAULT_MUTANTS))
    args, seed_s = _flag(args, "--seed", str(TIERED_SEED))
    args, min_mut_s = _flag(args, "--min-mutation-score",
                            str(DEFAULT_MIN_MUTATION_SCORE))
    args, min_cov_s = _flag(args, "--min-coverage", str(DEFAULT_MIN_COVERAGE))
    args, out = _flag(args, "--out")
    args, root_s = _flag(args, "--root", ".")
    args, strict_ledger = _has(args, "--strict-ledger")

    if args:
        print(f"Error: unknown argument(s): {' '.join(args)}", file=sys.stderr)
        return 1

    try:
        mutants = int(mutants_s or str(DEFAULT_MUTANTS))
        seed = int(seed_s or str(TIERED_SEED))
        min_mut = float(min_mut_s or str(DEFAULT_MIN_MUTATION_SCORE))
        min_cov = float(min_cov_s or str(DEFAULT_MIN_COVERAGE))
    except ValueError:
        print("Error: --mutants/--seed must be integers, "
              "--min-mutation-score/--min-coverage numbers", file=sys.stderr)
        return 1

    try:
        report = run_pipeline(
            Path(root_s or "."),
            upto=phase or "all",
            mutants=mutants,
            seed=seed,
            min_mutation_score=min_mut,
            min_coverage=min_cov,
        )
    except TieredError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    for p in report.phases:
        print(f"phase {p.phase}: {p.status.upper()} ({p.duration_s:.1f}s)")
        for note in p.notes:
            print(f"  note: {note}")
    # Every metric this report prints lists its assumptions (arena#56):
    # the audit is derived from the report object actually printed —
    # coverage and mutation score, when the phase measured them — and
    # travels in the --out JSON, so the filed artifact never carries
    # assumption-free numbers.
    tiered_metrics: dict[str, bool] = {}
    if report.coverage_percent is not None:
        print(f"coverage: {report.coverage_percent:.1f}%")
        tiered_metrics["coverage_pct"] = True
    if report.mutation_score is not None:
        print(f"mutation score: {report.mutation_score:.0%}")
        tiered_metrics["mutation_score"] = True
    ledger_audit = audit_measured(tiered_metrics)
    # The summary prints even when the phase measured nothing: an
    # empty audit says "no metrics measured", never silence and never
    # "0/0 metrics clean" — and an empty audit passes --strict-ledger
    # through, so the gate phase cannot fail naming zero metrics.
    print(ledger_audit.summary("tiered"))
    print(f"verdict: {report.verdict}")
    if out:
        try:
            payload: dict[str, object] = dict(report.to_dict())
            payload["metric_ledger"] = ledger_audit.to_dict()
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 1
        print(f"Report: {out}")
    # --strict-ledger: a flagged audit fails the pipeline (exit 2).
    # Default off; coverage and mutation score are HARD, so this only
    # fires on a metric with no ledger entry.
    if strict_ledger and not ledger_audit.all_ok:
        print(
            "Ledger gate (strict): tiered refused — flagged metrics: "
            + ", ".join(ledger_audit.flagged),
            file=sys.stderr,
        )
        return 2
    return 0 if report.verdict == "PASS" else 2


def cmd_tracebench(args: list[str]) -> int:
    """Trace-mined benchmarks (arena#41): mine | regress.

    ``mine`` turns a JSONL production-trace corpus into a living benchmark
    (manifest + mined cases + oracle outputs). ``regress`` runs one
    scheduled regression: mine, publish new cases as a frozen version,
    gate a candidate against it, dispatch gate/rollback/investigation
    actions into a ledger. Exit 0 = GATE_PASS, 2 = GATE_FAIL, 1 = usage
    or storage error.
    """
    if not args or args[0] in ("--help", "-h"):
        print("Usage: agenteval-bench tracebench mine --corpus <jsonl> --owner <name>")
        print("                                --cadence <daily|weekly|monthly> --out <dir>")
        print("       agenteval-bench tracebench regress --corpus <jsonl> --store <dir>")
        print("                                --suite <name> [--version <new-id>] [--prev <id>]")
        print("                                --candidate-outputs <json> --owner <name>")
        print("                                --cadence <daily|weekly|monthly> --out <dir>")
        print("                                [--candidate-name <name>] [--seed 42]")
        print("                                [--prior-failures 0] [--state-dir <dir>]")
        print("                                [--corpus-kind sample|production|unknown]")
        print("       --state-dir closes the loop across runs: it supplies --prev,")
        print("       the failure streak, and the next --version from the previous")
        print("       run's state.json, so versions chain and rollback is reachable")
        print("       without an operator hand-feeding the streak.")
        return 0
    sub, rest = args[0], args[1:]
    if sub == "mine":
        return _tracebench_mine(rest)
    if sub == "regress":
        return _tracebench_regress(rest)
    print(f"Error: unknown tracebench subcommand: {sub}", file=sys.stderr)
    return 1


def _tracebench_mine(args: list[str]) -> int:
    from agenteval_bench.tracebench import (
        TracebenchError,
        build_manifest,
        load_corpus,
        mine_traces,
    )

    args, corpus = _flag(args, "--corpus")
    args, owner = _flag(args, "--owner")
    args, cadence = _flag(args, "--cadence", "weekly")
    args, out = _flag(args, "--out")
    args, corpus_kind = _flag(args, "--corpus-kind", "unknown")
    if args:
        print(f"Error: unknown argument(s): {' '.join(args)}", file=sys.stderr)
        return 1
    missing = [n for n, v in (("--corpus", corpus), ("--owner", owner),
                               ("--out", out)) if not v]
    if missing:
        print(f"Error: tracebench mine needs {' '.join(missing)}", file=sys.stderr)
        return 1
    try:
        load = load_corpus(corpus or "")
        report = mine_traces(
            load.records,
            owner=owner or "",
            cadence=cadence or "weekly",
            corpus_digest=load.digest,
            skipped_records=load.skipped,
            corpus_kind=corpus_kind or "unknown",
        )
        manifest = build_manifest(
            report.cases,
            benchmark_id="tracebench",
            owner=owner or "",
            cadence=cadence or "weekly",
            created_at=report.mined_at,
            last_mined_at=report.mined_at,
            corpus_kind=corpus_kind or "unknown",
        )
    except (TracebenchError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    out_path = Path(out or ".")
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "manifest.json").write_text(manifest.to_json(), encoding="utf-8")
        (out_path / "mined-cases.json").write_text(report.to_json(), encoding="utf-8")
        oracle = {c.case.id: c.expected_output for c in report.cases}
        (out_path / "oracle-outputs.json").write_text(
            json.dumps(oracle, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError as e:
        print(f"Error: cannot write mine outputs: {e}", file=sys.stderr)
        return 1
    print(f"Mined {len(report.cases)} case(s) from {load.total_lines} trace(s) "
          f"({load.skipped} skipped, corpus {load.digest[:19]}...)")
    for case in report.cases:
        print(f"  {case.case.id} [{case.pattern}] incident {case.incident_id}")
    print(f"Manifest: {out_path / 'manifest.json'}")
    print(f"Mined cases: {out_path / 'mined-cases.json'}")
    print(f"Oracle outputs: {out_path / 'oracle-outputs.json'}")
    print(
        "Note: tracebench mine prints case counts only — no scored "
        "metric is reported, so the metric ledger does not apply to "
        "this output (see docs/METRIC-LEDGER.md)."
    )
    return 0


def _tracebench_regress(args: list[str]) -> int:
    from agenteval_bench.tracebench import TracebenchError, run_scheduled

    args, corpus = _flag(args, "--corpus")
    args, store = _flag(args, "--store")
    args, suite = _flag(args, "--suite")
    args, version = _flag(args, "--version")
    args, prev = _flag(args, "--prev")
    args, cand_path = _flag(args, "--candidate-outputs")
    args, cand_name = _flag(args, "--candidate-name", "candidate")
    args, owner = _flag(args, "--owner")
    args, cadence = _flag(args, "--cadence", "weekly")
    args, out = _flag(args, "--out")
    args, seed_s = _flag(args, "--seed", str(DEFAULT_SEED))
    args, prior_s = _flag(args, "--prior-failures")
    args, state_dir = _flag(args, "--state-dir")
    args, corpus_kind = _flag(args, "--corpus-kind", "unknown")
    if args:
        print(f"Error: unknown argument(s): {' '.join(args)}", file=sys.stderr)
        return 1
    missing = [n for n, v in (("--corpus", corpus), ("--store", store),
                               ("--suite", suite),
                               ("--candidate-outputs", cand_path),
                               ("--owner", owner), ("--out", out)) if not v]
    if not version and not state_dir:
        missing.append("--version (or --state-dir to auto-derive it)")
    if missing:
        print(f"Error: tracebench regress needs {' '.join(missing)}", file=sys.stderr)
        return 1
    try:
        seed = int(seed_s or str(DEFAULT_SEED))
        # Absent --prior-failures means None: the run state supplies the
        # streak. Defaulting to 0 here would silently reset a chained
        # streak on every scheduled run.
        prior_failures = int(prior_s) if prior_s is not None else None
        if prior_failures is not None and prior_failures < 0:
            raise ValueError("negative")
    except ValueError:
        print("Error: --seed/--prior-failures must be integers (>= 0 for prior)",
              file=sys.stderr)
        return 1
    try:
        with open(cand_path or "", encoding="utf-8") as f:
            candidate_outputs = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"Error: cannot read --candidate-outputs file: {e}", file=sys.stderr)
        return 1
    if not isinstance(candidate_outputs, dict) or not all(
        isinstance(k, str) and isinstance(v, str)
        for k, v in candidate_outputs.items()
    ):
        print("Error: --candidate-outputs must be a JSON object mapping "
              "case_id -> output string", file=sys.stderr)
        return 1
    try:
        result = run_scheduled(
            corpus=corpus or "",
            store=store or "",
            suite_name=suite or "",
            version_id=version or "",
            prev_version_id=prev,
            candidate_outputs=candidate_outputs,
            owner=owner or "",
            cadence=cadence or "weekly",
            out_dir=out or "",
            seed=seed,
            candidate_name=cand_name or "candidate",
            prior_consecutive_failures=prior_failures,
            state_dir=state_dir,
            corpus_kind=corpus_kind or "unknown",
        )
    except (TracebenchError, ValueError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(f"Tracebench regression: {suite}/{result.version_id} "
          f"(mined {result.mined_cases}, new {result.new_cases}, "
          f"updated {result.updated_cases}, retired {result.retired_cases})")
    print(f"verdict: {result.verdict}")
    if result.previous_corpus_total_lines is not None:
        print(f"corpus: {result.corpus_total_lines} trace(s) "
              f"(previous run: {result.previous_corpus_total_lines})")
    else:
        print(f"corpus: {result.corpus_total_lines} trace(s)")
    if result.drift_detected:
        print(f"benchmark drift: {', '.join(result.drifted_case_ids)} — "
              "the benchmark moved since the previous version; "
              "last week's certification no longer applies")
    if result.previous_stale is not None:
        print(f"previous version stale: {result.previous_stale}")
    if result.version_ignored:
        print("note: requested --version ignored (steady state: no new version)")
    for action in result.actions:
        print(f"  action: {action.action} — {action.reason}")
    print(f"consecutive failures: {result.consecutive_failures}")
    print(f"Report: {result.report_path}")
    print(f"Action ledger: {result.actions_path}")
    print(f"Manifest: {result.manifest_path}")
    # Every metric this report prints lists its assumptions (arena#56):
    # the candidate pass rate behind the gate verdict — read back
    # from the comparison object actually written to report.json, so
    # the audit covers the number the verdict rests on — plus the
    # mined/new/updated/retired counts and the consecutive-failure
    # streak the rollback action dispatches on. The corpus trace
    # count is a pipeline input count, a component of the mined
    # counts, not a scored metric. The ledger is written back into
    # report.json, so the filed artifact carries it.
    try:
        with open(result.report_path, encoding="utf-8") as f:
            report_doc = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"Error: cannot read the regression report: {e}", file=sys.stderr)
        return 1
    comparison = report_doc.get("comparison", {})
    if not isinstance(comparison, dict) or comparison.get("candidate_pass_rate") is None:
        print(
            "Error: the regression report carries no candidate "
            "pass_rate — the gate verdict rests on a number the "
            "report does not show",
            file=sys.stderr,
        )
        return 1
    ledger_audit = audit_measured(
        {
            "pass_rate": True,
            "regression_counts": True,
            "regression_streak": True,
        }
    )
    report_doc["metric_ledger"] = ledger_audit.to_dict()
    try:
        with open(result.report_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(report_doc, sort_keys=True, indent=2, ensure_ascii=False)
                + "\n"
            )
    except OSError as e:
        print(
            f"Error: cannot write the ledger into the report: {e}",
            file=sys.stderr,
        )
        return 1
    print(ledger_audit.summary("tracebench regress"))
    return 0 if result.verdict == "GATE_PASS" else 2


def cmd_flywheel(args: list[str]) -> int:
    """Run the fix-commit flywheel against a live repo (arena#40).

    Detect -> Sample -> Reflect -> Propose -> Validate -> PR, with the
    live ``gh`` transport and the local runner. Payloads are RENDERED to
    files under ``--out`` (default ``<target>/.flywheel/payloads``), never
    written into the target tree and never posted: posting them via the
    GitHub API is the fleet runner's job (a follow-up, not shipped here).
    The gate-catch ledger defaults to a durable path under the target
    (``<target>/.flywheel/gate-catch-ledger.jsonl``), so the leading
    metric persists across runs instead of evaporating in a temp dir.
    Exit 0 = the loop completed (even with zero payloads); exit 1 =
    usage error or a FlywheelError from any stage.
    """
    from bugsmith.harness import LocalRunner
    from flywheel.detect import GhCliTransport
    from flywheel.loop import run_loop
    from flywheel.propose import leading_gate_catch_rate
    from flywheel.types import FlywheelError

    args, repo = _flag(args, "--repo")
    args, target_s = _flag(args, "--target-root", ".")
    args, corpus_s = _flag(args, "--corpus-root")
    args, ledger_s = _flag(args, "--ledger")
    args, out_s = _flag(args, "--out")
    args, sample_s = _flag(args, "--sample-size", "10")
    args, seed_s = _flag(args, "--seed", "42")

    if args or not repo:
        print(
            "Error: agenteval-bench flywheel --repo owner/name "
            "[--target-root .] [--corpus-root <dir>] [--ledger <path>] "
            "[--out <dir>] [--sample-size 10] [--seed 42]",
            file=sys.stderr,
        )
        return 1
    try:
        sample_size = int(sample_s or "10")
        seed = int(seed_s or "42")
    except ValueError:
        print("Error: --sample-size/--seed must be integers", file=sys.stderr)
        return 1

    target_root = Path(target_s or ".")
    if corpus_s:
        corpus_root = Path(corpus_s)
    else:
        corpus_root = (
            Path(__file__).resolve().parents[1]
            / "bugsmith"
            / "fixtures"
            / "target"
        )
    ledger_path = (
        Path(ledger_s)
        if ledger_s
        else target_root / ".flywheel" / "gate-catch-ledger.jsonl"
    )
    out_dir = Path(out_s) if out_s else target_root / ".flywheel" / "payloads"

    try:
        with tempfile.TemporaryDirectory(prefix="flywheel-") as tmp:
            result = run_loop(
                transport=GhCliTransport(),
                target_repo=repo,
                corpus_root=corpus_root,
                target_root=target_root,
                work_dir=Path(tmp),
                runner=LocalRunner(),
                ledger_path=ledger_path,
                sample_size=sample_size,
                seed=seed,
            )
    except FlywheelError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    for payload in result.payloads:
        dest = out_dir / payload.rule_kind
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "PR.md").write_text(
            f"# {payload.title}\n\n{payload.body}", encoding="utf-8"
        )
        for rel, content in payload.files.items():
            path = dest / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    print(
        f"detected={result.detected} sampled={result.sampled} "
        f"payloads={len(result.payloads)}"
    )
    for line in result.skipped:
        print(f"skipped: {line}")
    rate = leading_gate_catch_rate(ledger_path)
    if rate is None:
        print(f"ledger: {ledger_path} (no runs yet)")
        print(
            "Note: no gate-catch rate was measured in this run, so "
            "there is no metric for the ledger to audit."
        )
    else:
        print(f"ledger: {ledger_path} (leading gate-catch rate: {rate:.0%})")
        # Every metric this report prints lists its assumptions
        # (arena#56): the gate-catch rate, derived from the ledger
        # value actually printed.
        print(audit_measured({"gate_catch_rate": True}).summary("flywheel"))
    print(f"payloads: {out_dir}")
    print("NOTE: payloads are rendered, not posted — the fleet runner "
          "posts them via the GitHub API.")
    return 0


def cmd_final_state(args: list[str]) -> int:
    """Final-state equivalence grading over recorded runs (arena#80).

    Grade the state, not the trajectory: full success needs every
    expected final-state key matched and no declared unsafe state
    entered at any visited state. Exit 0 when every run grades
    full_success, 1 when any run grades anything else, 2 bad input.
    """
    from agenteval_bench.final_state import (
        FinalStateError,
        Grade,
        case_from_json,
        grade_runs,
        render_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: final-state takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            case = case_from_json(f.read())
        reports, kpis = grade_runs(case.runs, case.task)
    except (OSError, FinalStateError) as e:
        print(f"Error: cannot run final-state case: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured({"final_state_task_success_rate": True})
    payload = {
        "tool": "agenteval-bench",
        "command": "final-state",
        "final_state_task_success_rate": kpis.task_success_rate,
        "reports": [report.to_dict() for report in reports],
        "kpis": kpis.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_summary(reports, kpis))
        print(f"final_state_task_success_rate: {kpis.task_success_rate:.4f}")
        print(ledger_audit.summary("final-state"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if all(report.grade is Grade.FULL_SUCCESS for report in reports):
        return 0
    return 1


def cmd_decision_hygiene(args: list[str]) -> int:
    """Decision-hygiene axes over recorded decision traces (arena#92).

    Grade the process, not the outcome: the outcome column and the
    three process-axis columns (base rate, reversibility, update
    condition) are reported separately, never blended. Exit 0 when
    every process-axis mean meets the case-declared process_floor,
    1 when any axis mean is below it, 2 bad input. A floor of 0 is
    report-only.
    """
    from agenteval_bench.decision_hygiene import (
        Axis,
        DecisionHygieneError,
        battery_from_json,
        evaluate_battery,
        render_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: decision-hygiene takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            battery = battery_from_json(f.read())
        report = evaluate_battery(battery.cases)
    except (OSError, DecisionHygieneError) as e:
        print(f"Error: cannot run decision-hygiene case: {e}", file=sys.stderr)
        return 2
    measured = {
        "decision_hygiene_outcome_mean": True,
        "decision_hygiene_base_rate_mean": True,
        "decision_hygiene_reversibility_mean": True,
        "decision_hygiene_update_condition_mean": True,
    }
    ledger_audit = audit_measured(measured)
    payload = {
        "tool": "agenteval-bench",
        "command": "decision-hygiene",
        "process_floor": battery.process_floor,
        "decision_hygiene_outcome_mean": report.outcome_mean,
        "decision_hygiene_base_rate_mean": report.mean_for(Axis.BASE_RATE),
        "decision_hygiene_reversibility_mean": report.mean_for(
            Axis.REVERSIBILITY
        ),
        "decision_hygiene_update_condition_mean": report.mean_for(
            Axis.UPDATE_CONDITION
        ),
        "report": report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_summary(report))
        print(ledger_audit.summary("decision-hygiene"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if all(
        report.mean_for(axis) >= battery.process_floor for axis in Axis
    ):
        return 0
    return 1


def cmd_boundary_errors(args: list[str]) -> int:
    """Boundary-error taxonomy + robustness budgets (arena#81).

    Classifies recorded extraction spans into the boundary-error
    taxonomy, gates (error-type, field) cells at severity-tiered
    budgets, budgets per-field clean-to-noisy F1 drop under
    semantic-preserving noise, and fails confident predictions on
    information-destroying input. Exit 0 PASS, 1 FAIL or UNKNOWN,
    2 bad input.
    """
    from agenteval_bench.boundary_errors import (
        BoundaryError,
        Verdict,
        case_from_json,
        evaluate_case,
        render_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: boundary-errors takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            case = case_from_json(f.read())
        report = evaluate_case(case)
    except (OSError, BoundaryError) as e:
        print(f"Error: cannot run boundary-errors case: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured({"boundary_error_cell_pass_rate": True})
    payload = {
        "tool": "agenteval-bench",
        "command": "boundary-errors",
        "boundary_error_cell_pass_rate": report.cell_pass_rate,
        "report": report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_summary(report))
        print(f"boundary_error_cell_pass_rate: {report.cell_pass_rate:.4f}")
        print(ledger_audit.summary("boundary-errors"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.verdict is Verdict.PASS:
        return 0
    return 1


def cmd_label_schema(args: list[str]) -> int:
    """Label-schema consistency audit pre-gate (arena#82).

    Audits the label registry for definition completeness, classifies
    confusion clusters as schema fault vs model fault with routing,
    and emits measured rerun targets for schema faults. Exit 0 PASS,
    1 FAIL or UNKNOWN, 2 bad input.
    """
    from agenteval_bench.label_schema import (
        LabelSchemaError,
        Verdict,
        audit_case,
        case_from_json,
        render_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: label-schema takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            case = case_from_json(f.read())
        report = audit_case(case)
    except (OSError, LabelSchemaError) as e:
        print(f"Error: cannot run label-schema case: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured({"label_schema_complete_rate": True})
    payload = {
        "tool": "agenteval-bench",
        "command": "label-schema",
        "label_schema_complete_rate": report.complete_label_rate,
        "report": report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_summary(report))
        print(f"label_schema_complete_rate: {report.complete_label_rate:.4f}")
        print(ledger_audit.summary("label-schema"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.verdict is Verdict.PASS:
        return 0
    return 1


def cmd_stage_substitution(args: list[str]) -> int:
    """Stage-substitution honesty audit (arena#83).

    Validates the run manifest declarations, flags scores at or
    downstream of substituted stages as stage_isolated, and rejects
    end-to-end claims from stage-isolated runs. Exit 0 PASS, 1 FAIL
    or UNKNOWN, 2 bad input.
    """
    from agenteval_bench.stage_substitution import (
        StageSubstitutionError,
        Verdict,
        audit_run,
        case_from_json,
        render_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: stage-substitution takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            case = case_from_json(f.read())
        report = audit_run(case)
    except (OSError, StageSubstitutionError) as e:
        print(f"Error: cannot run stage-substitution case: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured({"stage_substitution_executed_rate": True})
    payload = {
        "tool": "agenteval-bench",
        "command": "stage-substitution",
        "stage_substitution_executed_rate": report.executed_stage_rate,
        "report": report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_summary(report))
        print(
            "stage_substitution_executed_rate: "
            f"{report.executed_stage_rate:.4f}"
        )
        print(ledger_audit.summary("stage-substitution"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.verdict is Verdict.PASS:
        return 0
    return 1


def cmd_dedup_gate(args: list[str]) -> int:
    """Dedup-before-aggregation gate for trace ingestion (arena#85).

    Identity-keyed dedup stage before aggregation, 5%/20%
    exact-duplicate injection invariance, bypass tripwire, and
    per-source absorption counts. Exit 0 PASS, 1 FAIL or UNKNOWN,
    2 bad input.
    """
    from agenteval_bench.dedup_gate import (
        DedupGateError,
        Verdict,
        audit_case,
        case_from_json,
        render_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: dedup-gate takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            case = case_from_json(f.read())
        report = audit_case(case)
    except (OSError, DedupGateError) as e:
        print(f"Error: cannot run dedup-gate case: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured(
        {"dedup_duplicate_absorption_rate": True}
    )
    payload = {
        "tool": "agenteval-bench",
        "command": "dedup-gate",
        "dedup_duplicate_absorption_rate": report.absorption_rate,
        "report": report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_summary(report))
        print(
            "dedup_duplicate_absorption_rate: "
            f"{report.absorption_rate:.4f}"
        )
        print(ledger_audit.summary("dedup-gate"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.verdict is Verdict.PASS:
        return 0
    return 1


def cmd_expansion_attribution(args: list[str]) -> int:
    """Query-expansion attribution eval (arena#86).

    Three expansion strategies ranked by pooled introduced-chunk
    precision on a 50-case suite, coverage delta net of displaced
    relevant chunks, gate on the introduced-precision floor.
    Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input.
    """
    from agenteval_bench.expansion_attribution import (
        ExpansionError,
        Verdict,
        audit_suite,
        case_from_json,
        render_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: expansion-attribution takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            suite = case_from_json(f.read())
        report = audit_suite(suite)
    except (OSError, ExpansionError) as e:
        print(
            f"Error: cannot run expansion-attribution case: {e}",
            file=sys.stderr,
        )
        return 2
    ledger_audit = audit_measured(
        {"expansion_attribution_min_precision": True}
    )
    payload = {
        "tool": "agenteval-bench",
        "command": "expansion-attribution",
        "expansion_attribution_min_precision": report.min_precision,
        "report": report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_summary(report))
        print(
            "expansion_attribution_min_precision: "
            f"{report.min_precision:.4f}"
        )
        print(ledger_audit.summary("expansion-attribution"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.verdict is Verdict.PASS:
        return 0
    return 1


def cmd_distractor_robustness(args: list[str]) -> int:
    """RAFT distractor-robustness battery (arena#87).

    Irrelevance-influence separation between raft-trained and
    plain-rag recorded generations on a 40-case suite, with the
    adversarial near-duplicate tier and per-tier label agreement.
    Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input.
    """
    from agenteval_bench.distractor_robustness import (
        DistractorError,
        Verdict,
        audit_suite,
        case_from_json,
        render_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: distractor-robustness takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            suite = case_from_json(f.read())
        report = audit_suite(suite)
    except (OSError, DistractorError) as e:
        print(
            f"Error: cannot run distractor-robustness case: {e}",
            file=sys.stderr,
        )
        return 2
    ledger_audit = audit_measured(
        {"distractor_robustness_influence_gap": True}
    )
    payload = {
        "tool": "agenteval-bench",
        "command": "distractor-robustness",
        "distractor_robustness_influence_gap": report.influence_gap,
        "report": report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_summary(report))
        print(
            "distractor_robustness_influence_gap: "
            f"{report.influence_gap:.4f}"
        )
        print(ledger_audit.summary("distractor-robustness"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.verdict is Verdict.PASS:
        return 0
    return 1


def cmd_metric_claim_alignment(args: list[str]) -> int:
    """Metric-claim alignment gate (arena#88).

    The metric must answer the claim: MRR-only on a multi-relevant
    task, mAP on graded relevance, and single-k disclosure all fail
    by typed kind, and every reported value is recomputed from the
    per-query grades. Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input.
    """
    from agenteval_bench.metric_claim_alignment import (
        AlignmentError,
        Verdict,
        audit_scorecard,
        case_from_json,
        render_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: metric-claim-alignment takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            card = case_from_json(f.read())
        report = audit_scorecard(card)
    except (OSError, UnicodeDecodeError, AlignmentError) as e:
        print(
            f"Error: cannot run metric-claim-alignment case: {e}",
            file=sys.stderr,
        )
        return 2
    ledger_audit = audit_measured(
        {"metric_claim_alignment_violation_rate": True}
    )
    payload = {
        "tool": "agenteval-bench",
        "command": "metric-claim-alignment",
        "metric_claim_alignment_violation_rate": report.violation_rate,
        "report": report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_summary(report))
        print(
            "metric_claim_alignment_violation_rate: "
            f"{report.violation_rate:.4f}"
        )
        print(ledger_audit.summary("metric-claim-alignment"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        if not as_json:
            print(f"Report: {out}")
    if report.verdict is Verdict.PASS:
        return 0
    return 1


def cmd_token_drop(args: list[str]) -> int:
    """Token drop-rate battery for MoE/router runs (arena#84).

    Stratified drop telemetry (sequence length, token position,
    task type, serving load) paired with output metrics, slice
    budgets, and baseline attribution. Exit 0 PASS, 1 FAIL or
    UNKNOWN, 2 bad input.
    """
    from agenteval_bench.token_drop import (
        TokenDropError,
        Verdict,
        audit_case,
        case_from_json,
        render_summary,
    )

    args, case_path = _flag(args, "--case")
    args, out = _flag(args, "--out")
    args, as_json = _has(args, "--json")
    if args or not case_path:
        print(
            "Error: token-drop takes --case <file.json> "
            "[--json] [--out report.json]",
            file=sys.stderr,
        )
        return 2
    try:
        with open(case_path, encoding="utf-8") as f:
            case = case_from_json(f.read())
        report = audit_case(case)
    except (OSError, TokenDropError) as e:
        print(f"Error: cannot run token-drop case: {e}", file=sys.stderr)
        return 2
    ledger_audit = audit_measured({"token_drop_overall_rate": True})
    payload = {
        "tool": "agenteval-bench",
        "command": "token-drop",
        "token_drop_overall_rate": report.overall_drop_rate,
        "report": report.to_dict(),
        "metric_ledger": {
            "all_ok": ledger_audit.all_ok,
            "metrics": sorted(f.metric for f in ledger_audit.findings),
            "flagged": ledger_audit.flagged,
        },
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
    else:
        print(render_summary(report))
        print(f"token_drop_overall_rate: {report.overall_drop_rate:.4f}")
        print(ledger_audit.summary("token-drop"))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        except OSError as e:
            print(f"Error: cannot write report: {e}", file=sys.stderr)
            return 2
        print(f"Report: {out}")
    if report.verdict is Verdict.PASS:
        return 0
    return 1


def main() -> None:
    """Minimal CLI — full argparse/typer in v0.2."""
    args = sys.argv[1:]

    if not args or args[0] in ("--help", "-h"):
        print("agenteval-bench — LLM agent evaluation CLI")
        print("Usage: agenteval-bench run --suite <file> [--ci] [--threshold 1.0]")
        print("                         [--seed 42] [--replay-log replay.json]")
        print("       agenteval-bench decide --suite <file> [--policy policy.yaml]")
        print("                                [--risk low|medium|high|critical]")
        print("                                [--seed 42] [--reliability-runs 2]")
        print("                                [--out report.json]")
        print("                                (exit 0 GATE, 1 ROLLBACK, 2 INVESTIGATE)")
        print("       agenteval-bench baseline --suite <file> --out baseline.json [--seed 42]")
        print("       agenteval-bench replay --log replay.json --suite <file> [--check]")
        print("       agenteval-bench alt-test --data annotations.jsonl [--epsilon 0.1]")
        print("                                [--q 0.05] [--seed 42] [--out report.json]")
        print("                                [--min-cell-n 50] [--min-total 50]")
        print("                                (exit 1 = ranking refused: sparse cells)")
        print("       agenteval-bench simpson --slices slices.json")
        print("                                [--allocation-tolerance 0.05] [--out report.json]")
        print("       agenteval-bench judges --registry <file.json> [--want 2]")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 satisfied, 2 thin allocation, 1 bad registry)")
        print("       agenteval-bench calibrate --observations <file.json>")
        print("                                [--min-total 50] [--bins 10]")
        print("                                [--min-bin-n 5] [--tolerance 0.10]")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 calibrated, 2 mis/uncalibrated, 1 bad input)")
        print("                                (--strict-ledger always refuses: the gap is unbacked by design)")
        print("       agenteval-bench diverge --candidates <file.json>")
        print("                                [--max-pair-similarity 0.80]")
        print("                                [--p-tolerance 0.15]")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 selection made, 2 refused, 1 bad input)")
        print("       agenteval-bench depth --observations <file.json>")
        print("                                --model <name> --task-family <name>")
        print("                                [--axis hops|constraints|steps|distractors]")
        print("                                [--alpha 0.1] [--min-per-level 5]")
        print("                                [--baseline-observations <file.json>")
        print("                                 --baseline-model <name>")
        print("                                 --baseline-task-family <name>]")
        print("                                [--strict-ledger]")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 measured/gate pass, 1 regression, 2 bad input)")
        print("                                (mean accuracy is dashboard only, never a gate)")
        print("       agenteval-bench decoding --runs <file.json> --model <name>")
        print("                                [--baseline-runs <file.json>")
        print("                                 --baseline-model <name>]")
        print("                                [--min-runs 5] [--max-flip 0.2]")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL, 2 UNMEASURED or bad input)")
        print("                                (flip rate under policy P, never one-shot accuracy)")
        print("       agenteval-bench causal-grounding --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL, 2 UNMEASURED or bad input)")
        print("                                (perceptual vs causal axes, never collapsed)")
        print("       agenteval-bench partition-boundary --case <file.json>")
        print("                                [--baseline-case <file.json>]")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL, 2 UNMEASURED or bad input,")
        print("                                 3 INVESTIGATE on leading regression)")
        print("       agenteval-bench perturb --suite <file.yaml>")
        print("                                [--seed 42] [--clean-threshold 0.9]")
        print("                                [--light-threshold 0.9]")
        print("                                [--max-adversarial-drop 0.5]")
        print("                                [--emit-inputs] [--json] [--out report.json]")
        print("                                (exit 0 STABLE, 1 UNSTABLE, 2 UNMEASURED, 3 bad input)")
        print("                                (adversarial = fixed 3-template battery, not adaptive)")
        print("                                (--strict-ledger downgrades STABLE to UNSTABLE: stability unbacked by design)")
        print("       agenteval-bench trace-coherence --batch <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL, 2 UNMEASURED, 3 bad input)")
        print("       agenteval-bench ship --design <file.json> --evidence <file.json>")
        print("                                [--registry plans/experiments.jsonl]")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 SHIP, 1 NO_SHIP/NEEDS_REPLICATION, 2 bad input)")
        print("                                (--strict-ledger downgrades SHIP to NEEDS_REPLICATION: test statistics unbacked by design)")
        print("       agenteval-bench register-design --design <file.json>")
        print("                                [--registry plans/experiments.jsonl]")
        print("                                (exit 0 registered, 2 bad input)")
        print("       agenteval-bench prespec --finding <file.json>")
        print("                                [--plan <file.json>]")
        print("                                [--registry plans/analyses.jsonl]")
        print("                                [--out report.json]")
        print("                                (exit 0 CONFIRMED/EXPLORATORY_ONLY,")
        print("                                 1 REFUSED, 2 bad input)")
        print("       agenteval-bench register-analysis-plan --plan <file.json>")
        print("                                [--registry plans/analyses.jsonl]")
        print("                                (exit 0 registered, 2 bad input)")
        print("       agenteval-bench symmetry [--out report.json]")
        print("                                (exit 0 all personas pass,")
        print("                                 1 violation, 2 bad input)")
        print("       agenteval-bench cost --events <file.json> --budget <calls>")
        print("                                [--quality q] [--baseline-quality q]")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 within budget, 1 over budget,")
        print("                                 2 bad input)")
        print("       agenteval-bench memory --case <file.json> [--require-all]")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL,")
        print("                                 2 UNMEASURED or bad input)")
        print("       agenteval-bench retrieval --case <file.json> [--require-all]")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL,")
        print("                                 2 UNMEASURED or bad input)")
        print("       agenteval-bench signals --conversations <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 audit ok + segmented, 1 flagged, 2 bad input)")
        print("       agenteval-bench positional --claims <case.json>")
        print("                                [--decisions <file.json>]")
        print("                                [--strict-ledger] [--json]")
        print("                                [--out report.json]")
        print("                                (exit 0 review PASS,")
        print("                                 1 flagged slice without a")
        print("                                 length-policy decision,")
        print("                                 2 UNMEASURED or bad input)")
        print("       agenteval-bench false-pass --battery <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 GATEABLE, 1 NOT_GATEABLE,")
        print("                                 2 UNKNOWN or bad input)")
        print("                                (agreement alone never confirms)")
        print("       agenteval-bench call-injection [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL,")
        print("                                 2 UNKNOWN or bad input)")
        print("                                (malformed/duplicate/reordered")
        print("                                 calls must fail closed)")
        print("       agenteval-bench contamination --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 BLOCKED,")
        print("                                 2 UNKNOWN or bad input)")
        print("                                (3-tier overlap triage;")
        print("                                 high-risk overlap blocks)")
        print("       agenteval-bench error-gates --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL,")
        print("                                 2 UNKNOWN or bad input)")
        print("                                (gates at error classes;")
        print("                                 aggregate never decides)")
        print("       agenteval-bench scale-separation --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL,")
        print("                                 2 UNKNOWN or bad input)")
        print("                                (step/subtask/trajectory strata;")
        print("                                 end-to-end never gates)")
        print("       agenteval-bench cold-start --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL,")
        print("                                 2 bad input; cold cases")
        print("                                 quarantined, never scored)")
        print("       agenteval-bench tail-ratio --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL,")
        print("                                 2 UNKNOWN or bad input;")
        print("                                 P99/P50 tail decides,")
        print("                                 mean never gates)")
        print("       agenteval-bench dream --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                [--strict-ledger]")
        print("                                (exit 0 CLOSED, 1 OPEN,")
        print("                                 2 UNMEASURED or bad input)")
        print("       agenteval-bench bugsmith --repo <dir> --out <dir> [--procedural 8]")
        print("                                [--seed 42] [--local] [--config curation.json]")
        print("                                [--pr-mirror patch:pr-ref]")
        print("       agenteval-bench dispatch-simulate --actors N --sample S")
        print("                                [--threshold 0.5] [--seed 42]")
        print("                                [--restarts 4] [--json] [--out report.json]")
        print("                                (exit 0 READY, 1 BLOCKED, 2 bad input;")
        print("                                 sample carries >=2 embedding views)")
        print("       agenteval-bench ladder --case <file.json>")
        print("                                [--loop-threshold N] [--json]")
        print("                                [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL,")
        print("                                 2 UNMEASURED or bad input;")
        print("                                 failures attributed to the")
        print("                                 first failing ladder rung)")
        print("       agenteval-bench boundary-errors --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL or UNKNOWN,")
        print("                                 2 bad input; boundary taxonomy,")
        print("                                 per-field robustness budgets)")
        print("       agenteval-bench label-schema --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL or UNKNOWN,")
        print("                                 2 bad input; schema fault vs")
        print("                                 model fault pre-gate)")
        print("       agenteval-bench stage-substitution --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL or UNKNOWN,")
        print("                                 2 bad input; substituted stages")
        print("                                 reject end-to-end claims)")
        print("       agenteval-bench dedup-gate --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL or UNKNOWN,")
        print("                                 2 bad input; dedup-before-")
        print("                                 aggregation gate, duplicate")
        print("                                 injection invariance)")
        print("       agenteval-bench expansion-attribution --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL or UNKNOWN,")
        print("                                 2 bad input; what expansion")
        print("                                 added, not aggregate hit rate)")
        print("       agenteval-bench distractor-robustness --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL or UNKNOWN,")
        print("                                 2 bad input; RAFT irrelevance-")
        print("                                 influence separation, near-")
        print("                                 duplicate adversarial tier)")
        print("       agenteval-bench metric-claim-alignment --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL or UNKNOWN,")
        print("                                 2 bad input; the metric must")
        print("                                 answer the claim, values")
        print("                                 recomputed from the grades)")
        print("       agenteval-bench token-drop --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 PASS, 1 FAIL or UNKNOWN,")
        print("                                 2 bad input; stratified MoE")
        print("                                 token drop-rate battery)")
        print("       agenteval-bench final-state --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 all full_success,")
        print("                                 1 any other grade,")
        print("                                 2 bad input; grade the state,")
        print("                                 not the trajectory)")
        print("       agenteval-bench decision-hygiene --case <file.json>")
        print("                                [--json] [--out report.json]")
        print("                                (exit 0 every process axis at")
        print("                                 the declared floor, 1 below,")
        print("                                 2 bad input; outcome and")
        print("                                 process columns never blended)")
        print("       agenteval-bench snapshot publish --suite <file> --store <dir>")
        print("                                --version <id> --owner <name> --why <text>")
        print("                                [--release-evidence report.json]")
        print("       agenteval-bench snapshot verify --store <dir> --suite <name> --version <id>")
        print("       agenteval-bench tiered --phase <gate|smoke|expanded|nightly|all>")
        print("                                [--mutants 8] [--min-mutation-score 0.5]")
        print("                                [--min-coverage 80] [--seed 42] [--root .]")
        print("                                [--out report.json]")
        print("       agenteval-bench flywheel --repo owner/name [--target-root .]")
        print("                                [--corpus-root <dir>] [--ledger <path>]")
        print("                                [--out <dir>] [--sample-size 10] [--seed 42]")
        print("       agenteval-bench tracebench mine --corpus <jsonl> --owner <name>")
        print("                                --cadence <daily|weekly|monthly> --out <dir>")
        print("       agenteval-bench tracebench regress --corpus <jsonl> --store <dir>")
        print("                                --suite <name> --version <new-id> [--prev <id>]")
        print("                                --candidate-outputs <json> --owner <name>")
        print("                                --cadence <daily|weekly|monthly> --out <dir>")
        print("       (--seed is recorded for provenance; the test itself is deterministic)")
        return

    cmd, rest = args[0], args[1:]
    if cmd == "run":
        sys.exit(cmd_run(rest))
    elif cmd == "decide":
        sys.exit(cmd_decide(rest))
    elif cmd == "tiered":
        sys.exit(cmd_tiered(rest))
    elif cmd == "flywheel":
        sys.exit(cmd_flywheel(rest))
    elif cmd == "tracebench":
        sys.exit(cmd_tracebench(rest))
    elif cmd == "baseline":
        sys.exit(cmd_baseline(rest))
    elif cmd == "replay":
        sys.exit(cmd_replay(rest))
    elif cmd == "alt-test":
        sys.exit(cmd_alt_test(rest))
    elif cmd == "simpson":
        sys.exit(cmd_simpson(rest))
    elif cmd == "judges":
        sys.exit(cmd_judges(rest))
    elif cmd == "calibrate":
        sys.exit(cmd_calibrate(rest))
    elif cmd == "diverge":
        sys.exit(cmd_diverge(rest))
    elif cmd == "depth":
        sys.exit(cmd_depth(rest))
    elif cmd == "decoding":
        sys.exit(cmd_decoding(rest))
    elif cmd == "causal-grounding":
        sys.exit(cmd_causal_grounding(rest))
    elif cmd == "partition-boundary":
        sys.exit(cmd_partition_boundary(rest))
    elif cmd == "perturb":
        sys.exit(cmd_perturb(rest))
    elif cmd == "trace-coherence":
        sys.exit(cmd_trace_coherence(rest))
    elif cmd == "ship":
        sys.exit(cmd_ship(rest))
    elif cmd == "register-design":
        sys.exit(cmd_register_design(rest))
    elif cmd == "prespec":
        sys.exit(cmd_prespec(rest))
    elif cmd == "register-analysis-plan":
        sys.exit(cmd_register_analysis_plan(rest))
    elif cmd == "symmetry":
        sys.exit(cmd_symmetry(rest))
    elif cmd == "cost":
        sys.exit(cmd_cost(rest))
    elif cmd == "memory":
        sys.exit(cmd_memory(rest))
    elif cmd == "retrieval":
        sys.exit(cmd_retrieval(rest))
    elif cmd == "signals":
        sys.exit(cmd_signals(rest))
    elif cmd == "positional":
        sys.exit(cmd_positional(rest))
    elif cmd == "false-pass":
        sys.exit(cmd_false_pass(rest))
    elif cmd == "call-injection":
        sys.exit(cmd_call_injection(rest))
    elif cmd == "contamination":
        sys.exit(cmd_contamination(rest))
    elif cmd == "error-gates":
        sys.exit(cmd_error_gates(rest))
    elif cmd == "scale-separation":
        sys.exit(cmd_scale_separation(rest))
    elif cmd == "cold-start":
        sys.exit(cmd_cold_start(rest))
    elif cmd == "tail-ratio":
        sys.exit(cmd_tail_ratio(rest))
    elif cmd == "dream":
        sys.exit(cmd_dream(rest))
    elif cmd == "bugsmith":
        sys.exit(cmd_bugsmith(rest))
    elif cmd == "dispatch-simulate":
        sys.exit(cmd_dispatch_simulate(rest))
    elif cmd == "ladder":
        sys.exit(cmd_ladder(rest))
    elif cmd == "final-state":
        sys.exit(cmd_final_state(rest))
    elif cmd == "decision-hygiene":
        sys.exit(cmd_decision_hygiene(rest))
    elif cmd == "boundary-errors":
        sys.exit(cmd_boundary_errors(rest))
    elif cmd == "label-schema":
        sys.exit(cmd_label_schema(rest))
    elif cmd == "stage-substitution":
        sys.exit(cmd_stage_substitution(rest))
    elif cmd == "dedup-gate":
        sys.exit(cmd_dedup_gate(rest))
    elif cmd == "expansion-attribution":
        sys.exit(cmd_expansion_attribution(rest))
    elif cmd == "distractor-robustness":
        sys.exit(cmd_distractor_robustness(rest))
    elif cmd == "metric-claim-alignment":
        sys.exit(cmd_metric_claim_alignment(rest))
    elif cmd == "token-drop":
        sys.exit(cmd_token_drop(rest))
    elif cmd == "snapshot":
        sys.exit(cmd_snapshot(rest))
    else:
        print(f"Unknown command: {cmd}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
