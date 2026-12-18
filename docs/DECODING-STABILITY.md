# Decoding stability: repeated-run agreement, flip rate, cascade injection

Source: arena#63. Run the same reasoning task repeatedly under each
decoding policy and measure whether the answer holds. Acceptance for
a decision model is stated as "flip rate < X under policy P", not as
a one-shot accuracy. [adaptation: the matrix and the flip-rate
release criterion; established: autoregressive error amplification
and the consistent-wrong-majority failure of self-consistency]

## The problem

Early token variation in long chains amplifies: one wrong step
recursively conditions everything downstream, so decoding choice is
a reliability control, not a cosmetic setting. Self-consistency can
select a consistently wrong majority answer, and sampled chains can
share the same flawed assumption, so majority vote is not
verification. A single run per task measures none of this.

## The protocol

```
recorded runs (task x policy x seed)
  -> per-cell agreement, flip rate, pairwise flip, trace similarity,
     contradiction, stable-but-wrong
  -> gate: flip rate and agreement per cell, regression vs baseline
cascade: gold trace -> corrupt one early step -> recorded continuation
  -> recovery rate per corruption type
decision: repeated runs disagree -> abstain, log traces, route to review
```

### 1. The matrix

Policies are typed serving configs: `greedy`, `temp=<t>` for a
temperature sweep (0.0 is greedy and must be named greedy, so two
labels never describe one config), `beam=<w>`, and
`self_consistency(k=<k>,temp=<t>)`. The label is recorded on every
cell, so a result always names the config that produced it.

Per (task, policy) cell the report carries:

- agreement rate: the modal verdict share across runs;
- flip rate: `1 - agreement`, how often a run disagrees with the
  modal verdict;
- pairwise flip rate: `1 - sum(p_i^2)`, the probability two random
  runs disagree;
- trace similarity: mean pairwise step-level alignment (LCS F1 over
  normalized whole steps), not just final-answer match;
- contradiction: more than one distinct verdict in the cell, rolled
  up per policy as contradiction frequency;
- stable-but-wrong: a gold verdict is recorded and the modal verdict
  disagrees with it. This fails the gate at any agreement rate,
  including 1.0. A tied modal verdict has no stable answer and also
  fails.

A cell below `min_runs` (default 5, floor 3) is UNMEASURED: its raw
metrics are reported, it is never dropped, and the gate cannot pass
on it. One run always agrees with itself; that is not stability.
Duplicate run ids and a task whose runs disagree on gold verdict or
hops are refused as recording errors. Flip rate is also bucketed by
hops, the cross-link to the depth-scaling breakpoint (arena#61):
stability degrading with depth shows up as rising flip per bucket.

Honesty boundary: this is a protocol over recorded runs. The module
makes no network call and runs no model; recording provenance rests
on the operator, the same limit as every replay surface in this
repo. Trace similarity is exact-step alignment, not a semantic
claim: paraphrased traces score low even when they reason the same.
Missing steps make similarity unmeasured (None), never 1.0. The
report carries a fingerprint over model, policy, and recordings;
`verify_decoding_report` recomputes it. That is tamper-evidence,
not forgery-proof.

### 2. Single-step cascade injection

`corrupt_trace` takes a verified trace and corrupts exactly one
early step (index in the first half, so everything downstream is
conditioned on it) with hand-coded rules, kept syntactically
plausible:

- `wrong_numeric_step`: the first number in the step is altered;
- `bad_variable_binding`: an assignment is rebound to another
  variable from the trace;
- `dropped_assumption`: an assumption step is replaced by a
  continuation that drops it.

A step the rule cannot corrupt plausibly is refused, never faked,
and a late step is refused: corrupting the last step measures no
cascade. The corrupted prefix is fed back and the recorded
continuation is scored. Recovery means the final verdict is still
correct AND the corrupted step is explicitly corrected or
quarantined: the original step restored, or a `correction:` /
`quarantine:` marker naming the step index. A correct final answer
that never addressed the corruption is not recovery; the report
separates recovery rate, final-correct rate, and corrected rate per
corruption type. A type with no continuations is unmeasured, never
dropped. A model that never recovers has no internal error
containment.

### 3. The operational rule and the gate

`decide_from_runs` is the fallback path the eval measures alongside
the metric: repeated runs of one decision under one policy that
disagree block automated action. The decision abstains, logs every
run id and verdict, and routes to review. A single run also
abstains; unanimous runs act.

`check_decoding_gate` fails a measured cell over `max_flip_rate`
(default 0.2) or under `min_agreement` (default 0.8), a tied or
stable-but-wrong cell, a per-policy mean flip regression against a
baseline report, or a cascade recovery rate under the floor
(default 0.5) or regressed against a baseline cascade. A baseline
measured under a different policy set is UNMEASURED, never compared
across serving configs. Degenerate gate policies (min_runs < 3,
max_flip_rate >= 0.5, min_agreement <= 0.5) are refused outright.
Reports are plain dicts (`to_dict`) with a fingerprint, ready to
file in the immutable snapshot store (arena#38).

## CLI

```
agenteval-bench decoding --runs examples/decoding-runs.json --model scripted-example
agenteval-bench decoding --runs candidate.json --model cand \
    --baseline-runs baseline.json --baseline-model base --json --out report.json
```

Exit 0 = PASS, 1 = FAIL, 2 = UNMEASURED or bad input. `--model` is
required identity. The runs file is a JSON list of
`{task_id, policy, run_id, verdict, steps?, hops?, gold_verdict?}`
with `policy` an object like `{"kind": "temperature",
"temperature": 0.7}`; parsing is strict, unknown fields refused.

## Library

```python
from agenteval_bench.decoding_stability import (
    DecodingPolicy, DecodingRun, PolicyKind,
    analyze_decoding, check_decoding_gate, decide_from_runs,
)

runs = [
    DecodingRun(task_id="route-1",
                policy=DecodingPolicy(PolicyKind.TEMPERATURE, temperature=0.7),
                run_id=f"r{i}", verdict="approve", gold_verdict="approve")
    for i in range(5)
]
report = analyze_decoding(runs, model="my-model")
assert check_decoding_gate(report).passed
assert decide_from_runs(runs[:2]).outcome == "act"
```

## Demo

`PYTHONPATH=src python -m agenteval_bench.decoding_stability_demo`
runs the protocol offline on scripted runs: stable grid PASS,
flipping policy FAIL, wrong majority FAIL at agreement 1.0, single
run UNMEASURED, disagreement abstains, cascade recovery accounting,
and the CLI on the example file.
