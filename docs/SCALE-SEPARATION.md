# Scale-separated eval reporting

A single end-to-end score can pass every invariance check and
still swing wildly under a benign trace deformation: swap two
independent reads and a presentation-sensitive judge moves the
number while capability is unchanged. The positional baseline
shipped here is a first-divergence, prefix-credit grader, the
worst-case end of that family; per-position and edit-distance
graders move less. It is labelled context only wherever it
appears. The failure signal lives at
finer scales and is destroyed by premature global aggregation
(arena#101, adapted from Bronstein et al., Geometric Deep
Learning, sec. 3.4: scale separation and stability under small
deformations).

## The three strata

Every report carries exactly three strata, fine to coarse, each
with its own metric and declared floor:

- **step**: mean local step quality, every step weighted equally,
  worst step named.
- **subtask**: mean of per-subtask means (coarsening: every
  subtask weighted equally, however many steps it contains), worst
  subtask named. A large healthy subtask cannot drown a small
  failing one.
- **trajectory**: the declared outcome score, kept separate from
  the step evidence that produced it.

Aggregation runs in canonical step-id order, so a benign reorder
yields bit-identical strata, not merely close ones.

## The gate

`agenteval-bench scale-separation --case <file.json>` gates a
release on the stratified report only. The gate takes no
end-to-end score argument, and a case carrying only an
end-to-end score is refused by name. The positional end-to-end
baseline (longest-prefix order credit) is printed as context,
labelled context only, and never decides the exit code.

- Exit 0, PASS: every stratum at or above its declared floor
  (worst step and worst subtask gated against their own declared
  worst-member floors, so a collapsed member cannot dilute into
  a green mean), every benign deformation in the battery inside
  the declared stability bound, and both deformation classes
  exercised.
- Exit 1, FAIL: a red stratum or an out-of-bound deformation.
- Exit 2, UNKNOWN or bad input: including a battery missing a
  deformation class. Stability that was never measured cannot
  gate, and an identity battery entry measures nothing.

Floors and the stability bound are required declarations with no
defaults: a gate with an undeclared floor is a gate that cannot
fail.

## Benign deformations

A deformation is benign only when it preserves every step's
identity, subtask, and dependencies, keeps dependency order, and
changes tool outputs at most by whitespace. The deformed trace
carries re-judged scores (`scores` and `outcome_score` in the
recorded format): the same trace, presented differently, judged
again. Score movement under the presentation change is what the
battery measures, and movement beyond the declared bound fails
the gate. Anything that changes the trace itself is refused, at
case load and at gate time, so a different result cannot be
laundered into the battery. The recorded case format declares
deformations as an `order` permutation, an `outputs` replacement
map, or both, and every entry must carry a `judgment_id` distinct
from the original judgment, a complete re-judged `scores` map,
and a re-judged `outcome_score`. Omitted scores are refused:
absence is not a measurement. A trace whose steps are fully
dependency-chained cannot exercise the reorder class, and a trace
with one subtask, or only singleton subtasks, does not exercise
coarsening; both verdicts are UNKNOWN, honestly, until the trace
shape supports the measurement.

## Honest limits

Step scores and the outcome score are recorded judgments supplied
by the caller. This module separates scales, checks deformation
stability, and gates; it does not judge steps itself and does not
certify that the supplied scores were honestly produced. A report
is evidence only when it recomputes from its trace and policy
(`verify_stratified_report`), and a gate result recomputes its
own evidence at construction, so an assembled PASS does not
construct.
