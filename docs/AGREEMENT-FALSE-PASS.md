# Verifier false-pass battery (arena#72)

Generator and critic agree, but both misinterpret the same input. An
agreement gate passes the wrong answer, and nothing inside the gate
can see it: agreement measures correlation between two readers, not
correctness.

## What is measured

`agenteval_bench.agreement_false_pass` grades one agreement-gate
version on a recorded battery. Each case carries the generator's and
critic's interpretation labels, whether the critic accepted, an
independent truth label (human or executable test), and crowd reaction
counts (like/dislike on the answer).

- Joint misinterpretation is derived, never asserted: interpretations
  agree (normalized exact match of caller-assigned labels) and truth
  says the answer is wrong.
- The gate passes a case exactly when interpretations agree and the
  critic accepted. A false pass is a gate pass on a wrong answer.
- Reported per gate version, with Wilson 95% intervals, upper bound
  compared against policy (default at most 0.10):
  - false-pass rate: false passes over gate passes;
  - joint-pass rate: false passes over joint cases, overall and per
    declared misinterpretation mode.
- Status is `gateable`, `not_gateable` (measured and refuted), or
  `unknown` (too few joint cases, a declared mode below its floor, or
  too few correct agreements). A clean point estimate on a thin
  battery is `unknown`, not a pass.
- Policy has a canonical floor: stricter allowed, laxer refused. The
  report recomputes its status from its counts at construction, so
  `gateable` cannot be hand-minted.

## Agreement alone never confirms

`confirm_case(battery, report, case_id, evidence)` looks the case up
inside the measured battery and refuses when the report does not match
that battery (gate version, generator, critic, declared modes), so a
`gateable` status cannot be borrowed across gates or applied to a case
that was never recorded. It also refuses without an independent signal
(crowd, human label, or executable test) endorsing the case, when the
gate version is not `gateable`, when recorded truth refutes the case,
and when any supplied signal dissents. A measured gate is a property of a version
on a battery, not a per-case proof.

## Crowd labels are an eval input, not truth

Crowd reactions capture side-channel context the generator and critic
both missed, including agreed-but-wrong answers. They are wired in
three computed places: crowd-catch counts (false passes the crowd
majority rejected), the crowd-veto false-pass rate (the gate rate if a
crowd majority rejection vetoed the pass), and `confirm_case`, where a
crowd endorsement is checked against the recorded counts under a
quorum. The truth-source enum has no crowd member: a reaction can
never be recorded as ground truth.

## Run it

```bash
agenteval-bench false-pass --battery examples/agreement-false-pass-battery.json
# exit 0 gateable, 1 not_gateable, 2 unknown or bad input
PYTHONPATH=src python -m agenteval_bench.agreement_false_pass_demo
```

The example battery is a trapped gate: the critic accepts every shared
wrong reading, so it reports `not_gateable` with the crowd catching
all 80 false passes. The demo shows the clean, trapped, and thin
batteries side by side.

## Boundaries

Interpretations, truth labels, and crowd counts are caller-asserted
records; provenance is the caller's audit responsibility, which is why
the serialized report carries gate version, generator and critic ids,
declared modes, and policy next to the rates. Semantic equivalence of
free-text readings is not asserted: labels are canonical strings the
caller assigns, and differently labeled readings count as
disagreement. This suite grades an agreement gate; `proxy_validity`
grades a single sensor against human labels, and
`conversational_signals` extracts implicit feedback from text.
