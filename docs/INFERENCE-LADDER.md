# Inference-ladder failure attribution

"The agent failed" is not a root-cause analysis. Attribute every
failed run to the first rung of the inference ladder that broke, and
the benchmark output becomes a work list with an owner per rung
(arena#79).

Evidence level: adaptation. The ladder (input/state validation,
action selection, step execution, recovery, loop detection, task
completion, safety, latency/cost) and its per-rung failure signals
are adapted from the chapter "Evaluating Reliability and Control in
Computer-Using Agent Systems" (eval_8 ch.8, as recorded in arena#79);
the detectors, attribution semantics, and distribution are this
repo's construction.

## Mechanism

1. Record each run as a trace: params and required params, steps
   (tool, allowed tools, missing preconditions, status, error kind,
   state/args hashes, fallback and safety flags, duration, cost),
   final and expected final state, budgets.
2. A declarative signal table (`DEFAULT_SIGNALS` in
   `inference_ladder.py`) maps each rung to its failure signals:
   missing/ambiguous params and stale state; wrong tool and violated
   preconditions; unrecovered timeout/schema/tool errors; blind
   retry and unattempted fallback; repeated state/action without
   progress; wrong final state; unsafe-state entry; latency/cost
   budget breach. Adding a signal is adding a table row plus its detector; the policy
   refuses a table that drops a rung or duplicates a name.
3. Each run emits its rung trace (PASS / FAIL / UNMEASURED per rung,
   with the findings as evidence) and its first failing rung,
   earliest in ladder order. A missing param plus a wrong final
   state attributes to input validation: fix the input first.
4. The report carries the headline task-success rate beside the
   failure-attribution distribution: what fraction of failed runs
   belongs to each rung. The distribution is the diagnostic output.

Semantics worth knowing:

- Signals are derived from raw trace fields, never from a
  caller-supplied verdict. A run with no trace evidence is refused.
- A step error that is recovered (a later step succeeds) fails no
  rung. An unrecovered error attributes to recovery when recovery
  itself failed (blind retry of the unchanged call, or a declared
  fallback never attempted), and to step execution when recovery was
  attempted properly or no fallback existed.
- A rung PASSes only on complete recorded evidence for that rung:
  both input records (required params and params), both budgets
  with both totals, and on every step the rung's fields: recorded
  status (step execution), recorded fallback fields (recovery,
  once a step has failed), allowed tools and missing
  preconditions (action selection), action and state hash (loop),
  unsafe-state flag (safety). Absent status is not ok, absent
  fallback fields are not "no fallback", and absent action is not
  the tool name; each is UNMEASURED. The remaining absences are
  declared schema defaults: no ambiguous_params means none
  recorded, neither state version recorded means the stale-state
  signal is not applicable, required params recorded with no
  params record means none supplied (a missing-param failure),
  expected final state recorded with no final state means not
  reached (a task-completion failure), and loop identity is
  action plus state, so encode arguments into the action
  (args_hash is recovery evidence, not loop identity; a blind
  retry is the same tool with the same recorded args_hash and
  recorded fallback fields, so a changed-args retry is a
  corrected retry, never a blind one).
  Partial evidence is UNMEASURED, never a pass, and a run with any
  UNMEASURED rung is UNMEASURED overall (unless another rung
  positively FAILs it) and does not count toward the success rate. The one conditional rung is recovery, which is
  applicable only after a failed step: a clean run shows recovery
  UNMEASURED in its trace without blocking PASS. A run with no
  expected final state recorded cannot be a success.
- The loop rung fires when the same action repeats consecutively
  in the same state at or past `--loop-threshold` (default 3), with
  no intervening step. Progress, a changed state hash, breaks the
  loop by construction, and revisiting a state after progress
  elsewhere is not a loop.
- Recorded numbers must be finite and non-negative, on the typed
  API as well as in JSON. Duplicate JSON keys, non-JSON constants
  (NaN, Infinity), over-deep nesting, and numbers too large to
  represent are refused as bad input (exit 2), never a traceback
  and never a silent rewrite of the success criterion.

## Use

```bash
agenteval-bench ladder --case examples/ladder-case.json
agenteval-bench ladder --case case.json --loop-threshold 4 --json --out report.json
PYTHONPATH=src python -m agenteval_bench.inference_ladder_demo
```

Exit codes: 0 PASS (every run passed), 1 FAIL (at least one run
failed; the distribution says where), 2 UNMEASURED or bad input. The
shipped example contains failures on purpose, so it exits 1: one
clean run, one missing-param (input validation), one seeded loop
(loop detection), one blind retry (recovery).

## Honest limits

Attribution reads recorded traces; it does not run the agent, and a
rung is only as measured as the fields the recorder wrote down
(partially recorded rungs report UNMEASURED, not PASS, and block the
headline success rate). First failing rung is
ladder order, not temporal order and not a causal proof: it is the
earliest stage whose recorded signals fired, which is the right
first fix, not the only defect. Final-state equality is exact JSON
equality; semantic equivalence of final states is the recorder's
job, declared in what it records as the expected state. Exact means
true is not 1 and false is not 0 at any nesting depth; JSON has one
number type, so 1 and 1.0 are the same number.
