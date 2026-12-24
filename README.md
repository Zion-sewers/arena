# agenteval-bench

**pytest for agent outputs.**

![agenteval-bench](docs/hero.webp)

[![CI](https://github.com/Zion-sewers/agenteval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Zion-sewers/agenteval-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)

You test code with pytest. You test agents with vibes. agenteval-bench closes that gap: define eval suites in YAML, score outputs with deterministic matchers, track regressions across runs, and fail CI when the pass rate drops below your threshold.

Its sharpest trick is `bugsmith`: point it at any small pytest repo and it builds you an executable SWE-benchmark. It injects seeded AST-mutation bugs, validates each one inside Docker against the repo's own test suite, and keeps only bugs that break at least one test — with `FAIL_TO_PASS` / `PASS_TO_PASS` lists. Benchmark correctness defined by the machine, never by hand-written task lists.

## Watch it run

![agenteval-bench CI gate demo](docs/demo.gif)

*Live captures: a passing gate, then the same suite with one regressed recorded output — pass rate 75% vs threshold 90%, gate fails, exit code 2.*

## 60 seconds

```bash
git clone https://github.com/Zion-sewers/agenteval-bench && cd agenteval-bench
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
agenteval-bench run --suite examples/support-agent.yaml --ci --threshold 0.9
```

Exit 0: pass. Exit 2: the gate failed. Wire it into CI and agent regressions become red builds.

## How it works

![suite scoreboard](docs/scoreboard.svg)

Each eval suite rises to its pass rate against the dashed gate line. One suite below the gate is enough: the bar pulses red and the merge gate exits 2. The animation loops the verdict so the failure mode is unmissable.

## What it does

- Evaluator selection matrix: each case declares its `failure_mode`; the shipped `evaluator_matrix.yaml` registry maps it to the cheapest evaluator that reliably detects it (deterministic, reference, LLM judge, human). A heavier evaluator without a recorded justification, or any lighter one, fails suite loading; escalation conditions are evaluated per case and the report separates which evaluator produced each score (see docs/EVALUATOR-MATRIX.md).
- Deterministic matchers: `exact`, `contains`, `regex`, `json_schema`. No model calls, no flakiness.
- Replay mode: grade recorded outputs without burning inference budget.
- Regression tracking: compare runs, see which cases moved.
- Python API: `EvalSuite.from_yaml` + `EvalRunner.run(suite, agent_fn)` for live agents.
- Judge decorrelation: `agenteval-bench judges --registry examples/judges-registry.json` allocates judges from distinct model families (HOST != FAMILY) and reports unreachable judges as holes, never dropped.
- Judge calibration: `agenteval-bench calibrate --observations examples/calibration-observations.json` grades a judge's stated confidence against measured agreement; only a CALIBRATED judge's scores may gate, once a live judge transport exists (see docs/CALIBRATION.md).
- Coverage-gated ranking: `agenteval-bench alt-test --data annotations.jsonl` ranks judges only when every (judge, annotator) cell shares at least 50 items by default (override with `--min-cell-n`; floors below 50 void the source guarantee and warn); sparse cells are masked, never silently dropped, and a leaderboard with no rankable judge is refused (exit 1) — a leaderboard over tiny samples is not a ranking (see docs/COVERAGE.md).
- OEC ship gate: `agenteval-bench register-design --design examples/ship-design.json --registry examples/ship-registry.jsonl` registers the design in the hash chain, then `agenteval-bench ship --design examples/ship-design.json --evidence examples/ship-evidence.json --registry examples/ship-registry.jsonl` rules SHIP / NO_SHIP / NEEDS_REPLICATION for an agent change: OEC + guardrails pre-registered, SRM / A/A trust tests before results are read, surprising wins need replication (see docs/OEC.md).
- Anti-mode-collapse /diverge: `agenteval-bench diverge --candidates examples/diverge-candidates.json` runs a token-level near-duplicate check over 5 recorded candidates before selection on high-stakes choices: near-verbatim paraphrase sets are refused, the declared p_conventional is checked against the measured share of the conventional answer's cluster, and the selection records why the conventional answer won or lost; a single sample never decides a high-stakes choice. Protocol only: candidates and scores are caller-supplied, there is no live generation transport yet, and a diverse verdict is not a semantic-diversity claim (see docs/DIVERGE.md).
- Decoding stability: `agenteval-bench decoding --runs examples/decoding-runs.json --model <name>` builds the repeated-run matrix per decoding policy (greedy, temperature sweep, beam, self-consistency) and gates on flip rate and agreement per cell, never a one-shot accuracy: a consistently wrong majority fails at full agreement, a single run is UNMEASURED, and repeated-run disagreement abstains and routes to review. Single-step cascade injection measures recovery per corruption type. Protocol only: recorded runs, no live generation transport (see docs/DECODING-STABILITY.md).
- Causal grounding: `agenteval-bench causal-grounding --case examples/causal-grounding-case.json` runs the evidence-removal ablation battery (real vs blank vs random evidence, prompt held identical), single-factor counterfactual pairs, and absent-element probes as a causal axis reported separately from perceptual region checks, never collapsed into one score: a case that localizes correctly but answers from priors fails closed. Thresholds are declared per benchmark config, never hard-coded. Protocol only: recorded outputs for the CLI, caller-supplied runners for live runs (see docs/CAUSAL-GROUNDING.md).
- Perturbation stability: `agenteval-bench perturb --suite examples/perturbation-triple.yaml` grades a suite on three regimes — clean, lightly-perturbed, fully-adversarial — and reports all three pass rates plus the stability verdict: acceptance reads clean, light and the clean-to-adversarial drop together, never the worst case alone, and a single regime can never gate. Protocol only: adversarial is a fixed prompt-injection battery, not an adaptive adversary (see docs/PERTURBATION.md).
- Partition-boundary metrics: `agenteval-bench partition-boundary --case examples/partition-boundary-case.json` reports `partition_boundary_failure_rate` beside the headline rate for chunked/page/sharded pipelines, never folded into it: boundary intersection is derived from evidence spans, per-stratum acceptance policies (clean / noisy / adversarial / low-context) read production samples only and tighten to human review on breach until a remediated configuration restores them, every metric is tagged leading or lagging, and a leading regression against `--baseline-case` fires INVESTIGATE (exit 3) instead of FAIL or silence. Protocol only: recorded claims, no production sampling transport (see docs/PARTITION-BOUNDARY.md).
- Scale-separated reporting: `agenteval-bench scale-separation --case examples/scale-separation-case.json` reports step, subtask, and trajectory strata each against its own declared floor (worst step and worst subtask gated separately), and gates the release on the strata plus a benign-deformation stability battery that must exercise both classes (independent-step reorder, whitespace-equivalent outputs) with re-judged scores: the positional end-to-end score is printed as context only and can never gate, a small failing subtask cannot hide inside a healthy step mean, and unmeasured stability is UNKNOWN, not a pass. Protocol only: step and outcome scores are recorded judgments (see docs/SCALE-SEPARATION.md).
- Cold-start contamination control: `agenteval-bench cold-start --case examples/cold-start-case.json` validates a recorded run manifest whose per-case records carry the serving state at grading time: declared warmup probes (unscored, never per-case results) gate scoring, cold-graded cases are quarantined out of the headline mean into their own stratum, keep-alive and transport-identity checks between batches catch mid-run restarts and re-trigger warmup, and a manifest whose quarantined cases were scored into the headline fails validation. `EvalRunner.run(..., cold_start_policy=...)` grades through the same gate live (see docs/COLD-START.md).
- Workload-realism gate: `agenteval-bench workload-realism --case examples/workload-realism-case.json` scopes benchmark claims to the declared production workload matrix (input/output length and concurrency cells with production weights, versioned and hash-bound to the run record): a single fixed-length cell supports component claims only, selection and capacity claims require every required cell (weight at or above the declared threshold, at most 0.1) for every system claimed about, the profile-weighted aggregate is recomputed from per-cell results so a fixed-cell winner reversed by the production mix is visible in the report, and a claim missing a required cell is recorded UNSUPPORTED, never as a win. Re-weighting creates a new derived record; the original is never edited (see docs/WORKLOAD-REALISM.md).
- Step-coherence battery: `agenteval-bench trace-coherence --batch examples/trace-coherence.json` scores the reasoning trace (transition, contradiction, assumption, symbol, relevance) plus counterfactual faithfulness probes (docs/TRACE-COHERENCE.md).
- Depth scaling: `agenteval-bench depth --observations examples/depth-observations.json --axis hops --model scripted-depth-4 --task-family synthetic-chain` sweeps one complexity axis (hops, constraints, steps, distractors) with the other axes held constant, and reports accuracy, contradiction rate, and step-validity per level, fitted monotone, as a depth breakpoint plus degradation slope: the measured envelope is "envelope up to K hops" at a stated alpha and sample size, and mean accuracy is dashboard only, never a release gate. With `--baseline-observations` and `--baseline-model` the gate fails an earlier breakpoint or steeper slope even when mean accuracy rose. Protocol only: the CLI consumes pre-scored observations; the chain generator and scorer are library functions (see docs/DEPTH-SCALING.md).
- Multi-turn memory eval: `agenteval-bench memory --case examples/memory-case.json --require-all` grades the agent's own memory layer on recorded outputs: summarization fidelity, compaction correctness, contradiction regression (the loser never resurfaces), noise retention, and retrieval delta vs the no-memory baseline. Empty ground truth is UNMEASURED, never a vacuous pass (see docs/MEMORY-EVAL.md).
- Dream-state replay: `agenteval-bench dream --case examples/dream-replay.json` recomputes a systematic, agent-stratified sample of historical answers under a declared size/cadence/seed plan and diffs against the originals; every disagreement must carry a closed-taxonomy classification (`world_moved` / `prompt_imprecision` / `genuine_regression`) with typed evidence or the report stays OPEN, and a cause appearing across agents is systemic, so per-agent patches for it are rejected in favor of a shared fix covering every affected agent. Protocol only: recomputations are recorded inputs, no live agent transport (see docs/DREAM-REPLAY.md).

- Inference-ladder failure attribution: `agenteval-bench ladder --case examples/ladder-case.json` attributes every failed recorded run to its first failing rung (input validation, action selection, step execution, recovery, loop detection, task completion, safety, latency/cost) from a declarative per-rung signal table, emits the per-run rung trace, and reports the failure-attribution distribution beside the headline success rate. A recovered step error fails no rung; a blind retry attributes to recovery, not execution; partially recorded rungs are UNMEASURED, never passes, and block the headline success rate (recovery alone is conditional on a failed step), and a run with no expected final state cannot succeed (see docs/INFERENCE-LADDER.md).

## Honest limits

- The CLI replays recorded outputs. Live agent evaluation needs your own `agent_fn` through the Python API.
- LLM-as-judge is planned, not implemented.
- Bug-injection benchmarking needs Docker.
- v0.1.0, Alpha. The matchers are strict; the ecosystem is young.

---

Part of [Zion](https://github.com/Zion-sewers) — public infrastructure for trust in agents. The eval layer for the long-horizon era.
