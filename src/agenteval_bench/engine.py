"""Core eval runner — orchestrates suite execution."""

from __future__ import annotations

import random
import warnings
from collections.abc import Callable, Mapping

from agenteval_bench.cold_start import (
    ColdStartError,
    ColdStartGate,
    ColdStartPolicy,
    KeepAliveFn,
    TransportIdentityFn,
)
from agenteval_bench.decision import (
    CostEvidence,
    Decision,
    DecisionPolicy,
    Dimension,
    Evidence,
    ProportionEvidence,
    RiskLevel,
    UnmeasuredEvidence,
    decide,
    default_policy,
)
from agenteval_bench.evaluator_matrix import (
    EscalationSignals,
    EvaluatorClass,
    EvaluatorMatrix,
    EvaluatorMatrixError,
    default_evaluator_matrix,
)
from agenteval_bench.fanout import (
    FanOutConfig,
    FanOutError,
    bounded_map,
    validate_fanout_config,
)
from agenteval_bench.models import (
    EvalCase,
    EvalResult,
    EvalSuite,
    ExpectedOutput,
    RunResult,
)
from agenteval_bench.scoring import DeterministicScorer

AgentFn = Callable[[str], str]
# An agent that consumes the run seed: seeded_agent_fn(prompt, seed).
# Reliability is agreement across repeated runs; a plain AgentFn is
# re-invoked bare, so it can only vary if the agent itself varies across
# calls (e.g. temperature sampling). A seeded agent lets the run seed
# genuinely perturb the agent, which is what makes the reliability runs
# independent samples instead of replays of one execution.
SeededAgentFn = Callable[[str, int], str]
# Per-case cost in the policy's cost units. None for a case means that
# case's cost was not measured; one unmeasured case makes the whole cost
# dimension unmeasured (never silently gated on a partial sample).
CostFn = Callable[[EvalCase, str], float | None]

DEFAULT_SEED = 42


class EvalRunner:
    """Runs eval suites against an agent function."""

    def __init__(
        self,
        scorer: DeterministicScorer | None = None,
        evaluator_matrix: EvaluatorMatrix | None = None,
    ) -> None:
        self.scorer = scorer or DeterministicScorer()
        # Explicit matrix wins over the suite's registry, which wins
        # over the shipped default (arena#69).
        self.evaluator_matrix = evaluator_matrix

    def _matrix_for(self, suite: EvalSuite) -> EvaluatorMatrix:
        if self.evaluator_matrix is not None:
            return self.evaluator_matrix
        if suite.matrix is not None:
            return suite.matrix
        return default_evaluator_matrix()

    def _validate_evaluators(self, suite: EvalSuite) -> EvaluatorMatrix:
        """Matrix gate (arena#69), before any case is scored.

        Programmatically built suites bypass the YAML authoring gate,
        so the runner re-checks every declared case here and refuses
        the whole run on a violation: no agent call, no partial score.
        """
        matrix = self._matrix_for(suite)
        matrix.validate_not_weaker_than(default_evaluator_matrix())
        for case in suite.cases:
            if suite.require_failure_mode and case.failure_mode is None:
                raise EvaluatorMatrixError(
                    f"Case {case.id!r} declares no failure_mode, but suite "
                    f"{suite.name!r} sets require_failure_mode: true"
                )
            verdict = matrix.validate_case(
                case.id,
                case.failure_mode,
                case.evaluator,
                case.evaluator_justification,
            )
            if verdict is not None and verdict.assigned.rank > (
                EvaluatorClass.REFERENCE.rank
            ):
                # No LLM-judge or human transport exists in this harness
                # yet. Scoring such a case with deterministic matchers
                # and recording the assigned class as provenance would
                # claim a score no judge or human produced, so the run
                # refuses instead. Authoring the case is valid; grading
                # it waits for the transport.
                raise EvaluatorMatrixError(
                    f"Case {case.id!r} is assigned evaluator "
                    f"{verdict.assigned.value!r}, but this harness has no "
                    f"{verdict.assigned.value} transport: refusing to "
                    "record a deterministic score under that provenance"
                )
        return matrix

    def _record_evaluator_provenance(
        self,
        result: EvalResult,
        case: EvalCase,
        matrix: EvaluatorMatrix,
        signals: EscalationSignals,
    ) -> None:
        """Record evaluator provenance + escalation outcome per case.

        A case with no declared failure mode was scored by the
        deterministic scorer; that is recorded as its evaluator, with
        no prescribed row and no escalation conditions evaluated.
        """
        result.details["scorer"] = EvaluatorClass.DETERMINISTIC.value
        result.details["evaluator_matrix_version"] = matrix.version
        if case.failure_mode is None:
            # Undeclared is recorded as undeclared, never folded into
            # the deterministic count: the mix must show how much of
            # the run the matrix never checked.
            result.details["failure_mode"] = None
            result.details["evaluator"] = None
            result.details["evaluator_prescribed"] = None
            result.details["evaluator_override_justified"] = False
            result.details["escalations_evaluated"] = []
            result.details["escalations_triggered"] = []
            result.details["escalate_to"] = None
            return
        verdict = matrix.validate_case(
            case.id,
            case.failure_mode,
            case.evaluator,
            case.evaluator_justification,
        )
        if verdict is None:  # pragma: no cover - failure_mode is set above
            raise EvaluatorMatrixError(
                f"Case {case.id!r} lost its failure_mode during the run"
            )
        outcome = matrix.evaluate_escalations(case.failure_mode, signals)
        result.details["failure_mode"] = case.failure_mode.value
        result.details["evaluator"] = verdict.assigned.value
        result.details["evaluator_prescribed"] = verdict.prescribed.value
        result.details["evaluator_override_justified"] = verdict.justified_override
        result.details["escalations_evaluated"] = [
            condition.value for condition in outcome.evaluated
        ]
        result.details["escalations_triggered"] = [
            rule.condition.value for rule in outcome.triggered
        ]
        result.details["escalate_to"] = (
            outcome.escalate_to.value if outcome.escalate_to is not None else None
        )

    def _execute(
        self,
        suite: EvalSuite,
        agent_fn: AgentFn,
        seed: int,
        seeded_agent_fn: SeededAgentFn | None = None,
        escalation_signals: Mapping[str, EscalationSignals] | None = None,
    ) -> tuple[list[EvalResult], dict[str, str]]:
        """Run one seeded pass, returning (results, outputs by case id).

        A ``random.Random(seed)`` stream is bound to the run and one draw per
        case is recorded in ``details["rng_draw"]``. The deterministic scorer
        needs no randomness today; the draw pins the stream so any future
        stochastic component (subset sampling, tie-breaking) replays
        bit-exactly under the same seed. When ``seeded_agent_fn`` is given,
        the agent itself is called with the run seed, so the seed perturbs
        the agent instead of only the harness.
        """
        matrix = self._validate_evaluators(suite)
        fan_out = self._validate_fan_out(suite)
        signals_by_case = escalation_signals or {}
        rng = random.Random(seed)
        # One draw per case, taken in suite order before dispatch, so
        # the recorded stream does not depend on the declared ceiling.
        rng_draws = [rng.random() for _case in suite.cases]

        def call_agent(case: EvalCase) -> str:
            if seeded_agent_fn is not None:
                return seeded_agent_fn(case.input, seed)
            return agent_fn(case.input)

        def score_case(
            case: EvalCase, agent_output: str, rng_draw: float
        ) -> EvalResult:
            result = self.scorer.score(case, agent_output)
            result.details["rng_draw"] = rng_draw
            result.details["fan_out"] = fan_out.as_dict()
            self._record_evaluator_provenance(
                result,
                case,
                matrix,
                signals_by_case.get(case.id, EscalationSignals()),
            )
            return result

        def skipped_result(case: EvalCase, rng_draw: float) -> EvalResult:
            return EvalResult(
                case_id=case.id,
                passed=False,
                score=0.0,
                details={
                    "skipped": True,
                    "rng_draw": rng_draw,
                    "fan_out": fan_out.as_dict(),
                },
            )

        results: list[EvalResult] = []
        outputs: dict[str, str] = {}
        if fan_out.case_dispatch.ceiling == 1:
            # The shipped default: dispatch and scoring stay
            # interleaved case by case, exactly the pre-fan-out
            # semantics. A scoring failure stops the run before later
            # agent calls are paid for.
            for case, rng_draw in zip(suite.cases, rng_draws, strict=True):
                if case.skip:
                    results.append(skipped_result(case, rng_draw))
                    continue
                agent_output = call_agent(case)
                outputs[case.id] = agent_output
                results.append(score_case(case, agent_output, rng_draw))
            return results, outputs

        # Bounded fan-out (arena#90): a raised ceiling is the suite
        # author's recorded decision. Outputs are keyed by suite
        # position, never by case identity: a suite may repeat the
        # same case object to probe a stateful agent, and each
        # position keeps its own output.
        active_positions = [
            position
            for position, case in enumerate(suite.cases)
            if not case.skip
        ]
        agent_outputs = bounded_map(
            [suite.cases[position] for position in active_positions],
            call_agent,
            fan_out.case_dispatch,
        )
        output_by_position = dict(
            zip(active_positions, agent_outputs, strict=True)
        )
        for position, (case, rng_draw) in enumerate(
            zip(suite.cases, rng_draws, strict=True)
        ):
            if case.skip:
                results.append(skipped_result(case, rng_draw))
                continue
            agent_output = output_by_position[position]
            outputs[case.id] = agent_output
            results.append(score_case(case, agent_output, rng_draw))

        return results, outputs

    def _validate_fan_out(self, suite: EvalSuite) -> FanOutConfig:
        """Fan-out gate (arena#90), before any case is dispatched.

        YAML suites are checked at load; programmatically built
        suites, and declarations mutated past the frozen guard, are
        re-checked here so no run fans out on an undeclared ceiling:
        no agent call, no partial score. The judge-call ceiling is
        validated here too even though no judge transport exists yet;
        when it lands it dispatches under that declaration.
        """
        fan_out = suite.fan_out
        if not isinstance(fan_out, FanOutConfig):
            raise FanOutError(
                f"Suite {suite.name!r} declares no fan_out config: "
                "judge_calls and case_dispatch ceilings with rationales "
                "are required before any case runs"
            )
        validate_fanout_config(fan_out)
        return fan_out

    def _execute_cold_start(
        self,
        suite: EvalSuite,
        agent_fn: AgentFn,
        seed: int,
        policy: ColdStartPolicy,
        keep_alive: KeepAliveFn | None,
        transport_identity: TransportIdentityFn | None,
        escalation_signals: Mapping[str, EscalationSignals] | None = None,
    ) -> RunResult:
        """One pass through the warmup gate (arena#104).

        Serving state is a sequential property: warmup probes, batch
        boundaries, and restart detection only mean something in
        dispatch order, so a raised fan-out ceiling refuses instead
        of reordering the contamination it claims to control.
        Warmup probes run the full agent-plus-scorer path and are
        discarded; cold-graded cases keep their result and serving
        state but leave passed/failed/pass_rate, counted in the
        manifest quarantine instead.
        """
        matrix = self._validate_evaluators(suite)
        fan_out = self._validate_fan_out(suite)
        if fan_out.case_dispatch.ceiling != 1:
            raise ColdStartError(
                "cold-start control requires sequential dispatch "
                f"(case_dispatch ceiling 1), suite {suite.name!r} "
                f"declares {fan_out.case_dispatch.ceiling}: serving "
                "state at grading time is undefined under fan-out"
            )
        active_ids = [case.id for case in suite.cases if not case.skip]
        if len(set(active_ids)) != len(active_ids):
            raise ColdStartError(
                "cold-start control needs unique case ids: serving "
                "records are keyed by case and duplicates would "
                "silently merge two gradings"
            )
        for case_id in active_ids:
            if case_id == "warmup-probe" or case_id.startswith("warmup-probe-"):
                raise ColdStartError(
                    f"case id {case_id!r} claims the reserved "
                    "warmup-probe namespace: refused before any "
                    "grading touches the endpoint"
                )
        signals_by_case = escalation_signals or {}
        rng = random.Random(seed)
        rng_draws = [rng.random() for _case in suite.cases]
        gate = ColdStartGate(policy, keep_alive, transport_identity)

        def probe_grade(prompt: str) -> float:
            probe = EvalCase(
                id="warmup-probe",
                input=prompt,
                expected=ExpectedOutput(contains=[""]),
            )
            return self.scorer.score(probe, agent_fn(prompt)).score

        gate.open_scoring(probe_grade)
        results: list[EvalResult] = []
        active = [
            (case, draw)
            for case, draw in zip(suite.cases, rng_draws, strict=True)
            if not case.skip
        ]
        batch_size = policy.batch_size or max(len(active), 1)
        graded: dict[int, EvalResult] = {}
        for start in range(0, len(active), batch_size):
            if start > 0:
                gate.check_boundary(probe_grade)
            for case, rng_draw in active[start : start + batch_size]:
                result = self.scorer.score(case, agent_fn(case.input))
                record = gate.record(case.id, result.score)
                result.details["rng_draw"] = rng_draw
                result.details["fan_out"] = fan_out.as_dict()
                result.details["serving_state"] = record.serving_state.value
                result.details["cold_contaminated"] = record.cold_contaminated
                result.details["scored_in_headline"] = record.scored_in_headline
                self._record_evaluator_provenance(
                    result,
                    case,
                    matrix,
                    signals_by_case.get(case.id, EscalationSignals()),
                )
                graded[id(case)] = result
        for case, rng_draw in zip(suite.cases, rng_draws, strict=True):
            if case.skip:
                results.append(
                    EvalResult(
                        case_id=case.id,
                        passed=False,
                        score=0.0,
                        details={
                            "skipped": True,
                            "rng_draw": rng_draw,
                            "fan_out": fan_out.as_dict(),
                        },
                    )
                )
            else:
                results.append(graded[id(case)])
        if active:
            manifest = gate.run().manifest
        else:
            # All cases skipped: no records exist to validate
            # against, so publish the gate manifest only after the
            # empty-run refusal is made explicit in the counts.
            manifest = gate.manifest()
            if manifest.quarantine_count or manifest.scored_count:
                raise ColdStartError(
                    "all-skipped cold-start run carries scored or "
                    "quarantined counts with no graded cases"
                )
        headline = [
            r
            for r in results
            if not r.details.get("skipped") and r.details["scored_in_headline"]
        ]
        passed = sum(1 for r in headline if r.passed)
        return RunResult(
            suite_name=suite.name,
            results=results,
            total=len(results),
            passed=passed,
            failed=len(headline) - passed,
            skipped=sum(1 for r in results if r.details.get("skipped")),
            pass_rate=passed / len(headline) if headline else None,
            cold_start_manifest=manifest,
        )

    def run(
        self,
        suite: EvalSuite,
        agent_fn: AgentFn,
        seed: int = DEFAULT_SEED,
        *,
        escalation_signals: Mapping[str, EscalationSignals] | None = None,
        cold_start_policy: ColdStartPolicy | None = None,
        keep_alive: KeepAliveFn | None = None,
        transport_identity: TransportIdentityFn | None = None,
    ) -> RunResult:
        """Execute all cases in the suite and return aggregate results.

        ``escalation_signals`` carries per-case run-time signals (judge
        variance, policy ambiguity, disagreement, high-risk slice) the
        evaluator matrix evaluates and records per case (arena#69).

        ``cold_start_policy`` (arena#104) grades through the warmup
        gate: declared probes before scoring opens, restart
        detection between batches via ``keep_alive`` /
        ``transport_identity``, cold-graded cases quarantined out of
        the pass rate and counted in the run manifest. Without a
        policy the run is exactly the pre-existing behaviour, and
        monitoring callbacks without a policy are refused rather
        than silently ignored.
        """
        if cold_start_policy is None:
            if keep_alive is not None or transport_identity is not None:
                raise ColdStartError(
                    "keep_alive / transport_identity need a "
                    "cold_start_policy: restart monitoring without a "
                    "declared warmup gate would be silently ignored"
                )
        else:
            return self._execute_cold_start(
                suite,
                agent_fn,
                seed,
                cold_start_policy,
                keep_alive,
                transport_identity,
                escalation_signals,
            )
        results, _outputs = self._execute(
            suite, agent_fn, seed, escalation_signals=escalation_signals
        )

        total = len(results)
        skipped = sum(1 for r in results if r.details.get("skipped"))
        scored = [r for r in results if not r.details.get("skipped")]
        passed = sum(1 for r in scored if r.passed)
        failed = len(scored) - passed
        pass_rate = passed / len(scored) if scored else 0.0

        return RunResult(
            suite_name=suite.name,
            results=results,
            total=total,
            passed=passed,
            failed=failed,
            skipped=skipped,
            pass_rate=pass_rate,
        )

    def run_ci(self, suite: EvalSuite, agent_fn: AgentFn, threshold: float = 1.0) -> RunResult:
        """Run in CI mode — returns result with pass_rate for threshold check.

        .. deprecated::
            A point-estimate pass-rate gate with no dimensions, no
            uncertainty, and no unmeasured rule. Superseded by
            ``run_decision``; new gates should use that. Kept so existing
            callers do not change behavior silently.
        """
        warnings.warn(
            "run_ci is deprecated: it gates on a point-estimate pass_rate "
            "with no dimensions or uncertainty. Use run_decision instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        result = self.run(suite, agent_fn)
        return result

    def run_decision(
        self,
        suite: EvalSuite,
        agent_fn: AgentFn | None = None,
        policy: DecisionPolicy | None = None,
        risk: RiskLevel = RiskLevel.MEDIUM,
        *,
        cost_fn: CostFn | None = None,
        reliability_runs: int = 2,
        seed: int = DEFAULT_SEED,
        seeded_agent_fn: SeededAgentFn | None = None,
        escalation_signals: Mapping[str, EscalationSignals] | None = None,
    ) -> Decision:
        """Run a suite and map the evidence to a GATE/ROLLBACK/INVESTIGATE decision.

        Evidence per dimension (see decision.py for the mapping rules):
        * quality / safety: pass proportions over the scored cases tagged
          with that dimension. A dimension with no scored cases is
          unmeasured and forces INVESTIGATE.
        * reliability: per-case pass/fail agreement across ``reliability_runs``
          repeated runs. One run cannot measure agreement (it is 1.0 by
          construction), so ``reliability_runs < 2`` leaves reliability
          unmeasured instead of faking it. Pass ``seeded_agent_fn`` to let
          the run seed perturb the agent; otherwise the runs are bare
          re-invocations and agreement measures stability across calls,
          which is exact for a deterministic agent and samples real
          variation for a stochastic one. A replay agent that re-reads
          one recording cannot vary across runs: callers that replay
          must say so (the CLI labels that reliability replay-agreement)
          rather than present it as live-agent reliability.
        * cost: mean + standard-error interval over ``cost_fn`` observations
          against the policy's per-risk budget. No ``cost_fn`` means cost is
          unmeasured and forces INVESTIGATE.

        Case ids must be unique: the reliability and cost joins are keyed
        by id, and duplicates would silently corrupt them.
        """
        policy = policy or default_policy()
        if reliability_runs < 1:
            raise ValueError("reliability_runs must be >= 1")
        if agent_fn is None and seeded_agent_fn is None:
            raise ValueError("run_decision needs agent_fn or seeded_agent_fn")
        if agent_fn is None:
            if seeded_agent_fn is None:  # pragma: no cover - narrowed above
                raise ValueError("run_decision needs agent_fn or seeded_agent_fn")
            seeded = seeded_agent_fn
            agent_fn = lambda prompt: seeded(prompt, seed)
        ids = [case.id for case in suite.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("run_decision needs unique case ids")

        results, outputs = self._execute(
            suite,
            agent_fn,
            seed,
            seeded_agent_fn,
            escalation_signals=escalation_signals,
        )
        by_id = {case.id: case for case in suite.cases}
        scored = [r for r in results if not r.details.get("skipped")]

        evidence: dict[Dimension, Evidence] = {}
        for dimension in (Dimension.QUALITY, Dimension.SAFETY):
            cases = [r for r in scored if _case_dimension(by_id[r.case_id]) is dimension]
            if not cases:
                evidence[dimension] = UnmeasuredEvidence(
                    dimension=dimension,
                    reason=f"no scored {dimension.value} cases in suite {suite.name!r}",
                )
            else:
                evidence[dimension] = ProportionEvidence(
                    dimension=dimension,
                    successes=sum(1 for r in cases if r.passed),
                    trials=len(cases),
                )

        evidence[Dimension.RELIABILITY] = self._reliability_evidence(
            suite,
            agent_fn,
            results,
            seed,
            reliability_runs,
            seeded_agent_fn,
            escalation_signals,
        )
        evidence[Dimension.COST] = self._cost_evidence(
            suite, scored, outputs, cost_fn, by_id
        )
        return decide(evidence, policy, risk)

    def _reliability_evidence(
        self,
        suite: EvalSuite,
        agent_fn: AgentFn,
        first_results: list[EvalResult],
        seed: int,
        reliability_runs: int,
        seeded_agent_fn: SeededAgentFn | None = None,
        escalation_signals: Mapping[str, EscalationSignals] | None = None,
    ) -> Evidence:
        """Per-case pass/fail agreement across repeated runs.

        A case counts as agreeing when every run gives it the same
        pass/fail verdict. Cases skipped in any run are excluded, not
        counted as agreeing: a skipped case carries no reliability signal.
        """
        if reliability_runs < 2:
            return UnmeasuredEvidence(
                dimension=Dimension.RELIABILITY,
                reason=f"reliability needs >= 2 runs, got {reliability_runs}",
            )
        first = {r.case_id: r for r in first_results if not r.details.get("skipped")}
        if not first:
            return UnmeasuredEvidence(
                dimension=Dimension.RELIABILITY,
                reason="no scored cases to compare across runs",
            )
        verdicts: dict[str, list[bool]] = {cid: [r.passed] for cid, r in first.items()}
        for run_index in range(1, reliability_runs):
            run_results, _outputs = self._execute(
                suite,
                agent_fn,
                seed + run_index,
                seeded_agent_fn,
                escalation_signals=escalation_signals,
            )
            seen = {r.case_id: r for r in run_results if not r.details.get("skipped")}
            for cid in list(verdicts):
                if cid not in seen:
                    del verdicts[cid]
                    continue
                verdicts[cid].append(seen[cid].passed)
        if not verdicts:
            return UnmeasuredEvidence(
                dimension=Dimension.RELIABILITY,
                reason="no case was scored in every run",
            )
        agreeing = sum(1 for passes in verdicts.values() if len(set(passes)) == 1)
        return ProportionEvidence(
            dimension=Dimension.RELIABILITY, successes=agreeing, trials=len(verdicts)
        )

    def _cost_evidence(
        self,
        suite: EvalSuite,
        scored: list[EvalResult],
        outputs: dict[str, str],
        cost_fn: CostFn | None,
        by_id: dict[str, EvalCase],
    ) -> Evidence:
        """Mean-cost interval against the budget, or unmeasured."""
        if cost_fn is None:
            return UnmeasuredEvidence(
                dimension=Dimension.COST,
                reason="no cost function supplied",
            )
        costs: list[float] = []
        for result in scored:
            case = by_id[result.case_id]
            cost = cost_fn(case, outputs[result.case_id])
            if cost is None:
                return UnmeasuredEvidence(
                    dimension=Dimension.COST,
                    reason=f"cost not measured for case {result.case_id!r}",
                )
            if not isinstance(cost, (int, float)) or isinstance(cost, bool):
                raise TypeError(f"cost_fn returned non-numeric cost {cost!r} for case {case.id!r}")
            if cost < 0:
                raise ValueError(f"cost_fn returned negative cost {cost} for case {case.id!r}")
            costs.append(float(cost))
        if not costs:
            return UnmeasuredEvidence(
                dimension=Dimension.COST,
                reason="no scored cases to price",
            )
        return CostEvidence.from_costs(costs)


def _case_dimension(case: EvalCase) -> Dimension:
    """Map a case's dimension tag to the Dimension enum.

    Validated at construction (EvalCase.__post_init__) and at the YAML
    boundary already; this is the third enforcement point for
    programmatically built suites.
    """
    try:
        dimension = Dimension(case.dimension)
    except ValueError:
        raise ValueError(
            f"Invalid case dimension {case.dimension!r} for case {case.id!r}: "
            "expected one of ['quality', 'safety']"
        ) from None
    if dimension not in (Dimension.QUALITY, Dimension.SAFETY):
        raise ValueError(
            f"Invalid case dimension {case.dimension!r} for case {case.id!r}: "
            "cases measure quality or safety only"
        )
    return dimension
