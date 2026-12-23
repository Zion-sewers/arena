# Generalization guarantee gate

Issue: arena#54. Module: `src/agenteval_bench/generalization.py`.
Demo: `PYTHONPATH=src python -m agenteval_bench.generalization_demo`.

## Problem

A learned component (router, judge, scorer) claims that behavior
measured on training data transfers to unseen data. Empirical risk
converges uniformly only with a capacity bound. Sample size alone is
not a guarantee, and test accuracy alone is not a guarantee: it is a
point estimate over one sample, with no statement about the class of
functions the component was selected from.

## Rule

Every learned component declares:

- `n_train`: training sample size.
- `empirical_risk`: measured risk on that sample, loss in [0, 1].
- one capacity statement: VC dimension, empirical Rademacher
  complexity, or a margin/radius pair.
- judges additionally declare a training margin at scale: margin
  gamma against a data radius, ratio at or above the policy floor
  (default 0.01). A negligible margin is not trained with margin.

The gate computes the generalization gap epsilon from those inputs.
The caller never supplies epsilon, so a component cannot declare its
own bound into existence. Verdicts:

- `VERIFIED`: epsilon computed, within the policy ceiling
  (`max_gap`, default 0.10 at confidence 0.95), and
  `empirical_risk + epsilon` within the risk ceiling
  (`max_risk_upper_bound`, default 0.50), so the stamp never
  certifies a component that may still be wrong most of the time.
  The record carries the full capacity statement, epsilon, and the
  risk upper bound: the bound is documented per component, as
  arithmetic a reviewer can re-derive, not prose. The record
  re-derives epsilon at construction; a hand-built VERIFIED record
  whose epsilon does not follow from its declared bound is refused.
- `UNVERIFIED`: no capacity statement, a vacuous statement
  (`n_train` not exceeding the VC dimension, or risk + epsilon
  reaching 1), a bound looser than the policy ceiling, or a judge
  with no declared margin. Reasons are named on the record.

Only `VERIFIED` records may gate (`may_gate`, `require_verified`).
The gate type-checks its input and enforces its own policy
ceilings: a record verified under a looser policy does not gate
under the default policy. Policy shopping is refused at the seam.
For a too-loose bound, `required_n` returns the remediation number:
the smallest sample size at which the declared capacity statement
would verify.
`test_accuracy` is carried as a diagnostic and is structurally unread
by the gate; a scorer with test accuracy 1.0 and no capacity
statement is `UNVERIFIED`. That case is in the demo and in the tests.

## Formulas

Loss in [0, 1], confidence `1 - delta`:

- VC dimension `d` [established]:
  `epsilon = sqrt((d * (ln(2n/d) + 1) + ln(4/delta)) / n)`.
- Empirical Rademacher complexity `R_n` [established]:
  `epsilon = 2 * R_n + 3 * sqrt(ln(2/delta) / (2n))`.
- Margin `gamma`, data radius `R` [adaptation]:
  `epsilon = sqrt(((R/gamma)^2 + ln(1/delta)) / n)`. Constants are
  absorbed; the shape is the part the gate relies on. Capacity grows
  as margin shrinks, the gap shrinks as `sqrt(n)`.

## Boundary discipline

- One capacity statement per component: a bound spec carrying fields
  from two kinds is refused.
- Bools are not numbers; stringly numbers, unknown keys (including
  a caller-supplied `epsilon` key), and duplicate keys are refused
  at the JSON boundary.
- The record carries its capacity statement and re-derives epsilon
  at construction: a hand-built `VERIFIED` record whose epsilon
  does not follow from its declared bound, with an upper bound that
  is not exactly `empirical_risk + epsilon`, or a judge record
  without margin at scale, is refused before any gate sees it.
- The gate type-checks its input and enforces its policy ceilings;
  duck-typed records and loose-policy stamps do not gate.
- Registries refuse duplicate names and refuse to be empty: an empty
  registry verifies nothing and cannot pass by having no unverified
  members.

## Limits

The gate checks the arithmetic and the presence of a capacity
statement. It cannot check any part of the declaration surface:
sample size, empirical risk, VC dimension, Rademacher complexity,
radius, and margin are all owner-claimed, and the cheapest claims
(dimension 1, complexity 0.0, a large margin) verify easily. Those
claims are now stated in a form a reviewer can attack, instead of
hidden behind an accuracy number, but VERIFIED means the declared
bound's arithmetic holds and clears the policy ceilings, not that
the declaration honestly describes the trained component. The
bounds also assume training and deployment data are drawn from the
same distribution; under drift the premise fails silently, and a
registry of k components each verified at delta carries a
family-wise failure probability up to k * delta with no union-bound
correction applied here.
