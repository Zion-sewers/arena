# Evaluator-to-failure-mode selection matrix (arena#69)

## Problem

A benchmark case can be graded by the wrong evaluator class in both
directions. An LLM judge spent on a schema check burns budget and adds
judge variance where deterministic code would have caught the failure.
Exact-match spent on an open-ended answer rejects valid outputs and
measures string equality, not quality. Advice does not stop either;
the harness has to check.

## Mechanism

The cheapest-first ladder:

1. `deterministic`: structural, contract, and trace-based validators.
2. `reference`: reference-based metrics against labeled targets.
3. `llm_judge`: LLM-as-a-judge with a fixed rubric.
4. `human`: human review, high-risk or policy-nuance only.

The registry `src/agenteval_bench/evaluator_matrix.yaml` ships with the
harness and maps each failure mode to the cheapest evaluator that can
reliably detect it, with explicit escalation conditions:

| failure_mode | evaluator | escalates when |
| --- | --- | --- |
| `structural_contract` | `deterministic` | policy ambiguity detected, to `human` |
| `trace_action_claim` | `deterministic` | judge/validator disagreement or policy ambiguity, to `human` |
| `labeled_target` | `reference` | disagreement to `llm_judge`; policy ambiguity to `human` |
| `open_ended_quality` | `llm_judge` | judge variance above band, high-risk slice, or policy ambiguity, to `human` |
| `policy_ambiguity` | `human` | never (top of the ladder) |

A case declares `failure_mode:` and optionally `evaluator:`:

```yaml
cases:
  - id: order-status-json
    failure_mode: structural_contract
    evaluator: deterministic
    input: "Return the status of order 5512 as JSON."
    expected:
      json_schema:
        required: ["order_id", "status"]
```

Omitting `evaluator:` assigns the prescribed class. The check runs at
suite load (authoring time) and again before a run scores anything, so
programmatically built suites get the same gate:

- Lighter than prescribed: refused outright, justification or not. A
  lighter evaluator cannot reliably detect the declared failure.
- Heavier than prescribed: refused unless the case records a
  non-empty `justification:` (alias `evaluator_justification:`).
- `evaluator:` without `failure_mode:`: refused. The choice has no
  matrix row to check against.
- Unknown failure mode or evaluator names: refused at the YAML
  boundary, never silently defaulted.

YAML suites require the declaration, with no opt-out:
`require_failure_mode: false` in a suite file is refused. A suite may
reference its own registry with `evaluator_matrix: <path>` (relative
to the suite file); the registry must cover every failure mode
exactly once, escalations must go to a heavier class, and the variance
condition must carry a threshold band. A local registry may only be
stricter than the shipped matrix: prescribed evaluators must match it
exactly (a heavier prescription would legitimize a heavier evaluator
without justification; a lighter one cannot detect the failure), and
every shipped escalation must survive, to at least as heavy a target,
with a variance band no wider than shipped. Added escalations are
allowed; removed or softened ones are refused.

## Run time

Escalation conditions are evaluated per case from caller-supplied
signals (`EvalRunner.run(..., escalation_signals={case_id:
EscalationSignals(...)})`: judge score variance, policy ambiguity,
judge/validator disagreement, high-risk slice) and recorded in the
per-case result: `escalations_evaluated`, `escalations_triggered`,
`escalate_to`. An unmeasured signal never triggers; the condition is
still recorded as evaluated.

Every scored result also records provenance: `failure_mode`,
`evaluator` (the assigned class), `evaluator_prescribed`,
`evaluator_override_justified`, and `scorer` (the implementation that
produced the number). `RunResult.evaluator_mix()` and the run summary
separate scored cases by evaluator class, so the evaluator mix is
visible per benchmark version.

Honest limit: this harness has no LLM-judge or human transport yet. A
case assigned `llm_judge` or `human` is valid to author and passes the
matrix gate, but a run refuses to grade it rather than record a
deterministic score under judge or human provenance. Escalation to
`human` is recorded as routing on a deterministically or
reference-graded case; it does not claim a human graded it.

## Evidence level

Adaptation. The ladder and the failure-mode table are a published
pattern from the evaluation literature (evaluator types: deterministic,
reference-based, judge, human, with escalation conditions). The
harness-wired enforcement, the refusal rules, and the provenance
recording are this repo's design. Judge calibration and evaluator
versioning policy are separate concerns, not decided here.
