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
- judges additionally declare a training margin.

The gate computes the generalization gap epsilon from those inputs.
The caller never supplies epsilon, so a component cannot declare its
own bound into existence. Verdicts:

- `VERIFIED`: epsilon computed, within the policy ceiling
  (`max_gap`, default 0.10 at confidence 0.95), and
  `empirical_risk + epsilon < 1`. The record carries epsilon and the
  risk upper bound: the bound is documented per component, as
  arithmetic, not prose.
- `UNVERIFIED`: no capacity statement, a vacuous statement
  (`n_train` not exceeding the VC dimension, or risk + epsilon
  reaching 1), a bound looser than the policy ceiling, or a judge
  with no declared margin. Reasons are named on the record.

Only `VERIFIED` records may gate (`may_gate`, `require_verified`).
`test_accuracy` is carried as a diagnostic and is structurally unread
by the gate; a scorer with test accuracy 1.0 and no capacity
statement is `UNVERIFIED`. That case is in the demo and in the tests.

## Formulas

Loss in [0, 1], confidence `1 - delta`:

- VC dimension `d` [established]:
  `epsilon = sqrt((d * (ln(2n/d) + 1) + ln(4/delta)) / n)`.
- Empirical Rademacher complexity `R_n` [established]:
  `epsilon = 2 * R_n + sqrt(ln(2/delta) / (2n))`.
- Margin `gamma`, data radius `R` [adaptation]:
  `epsilon = sqrt(((R/gamma)^2 + ln(1/delta)) / n)`. Constants are
  absorbed; the shape is the part the gate relies on. Capacity grows
  as margin shrinks, the gap shrinks as `sqrt(n)`.

## Boundary discipline

- One capacity statement per component: a bound spec carrying fields
  from two kinds is refused.
- Bools are not numbers, stringly numbers are refused at the JSON
  boundary, unknown keys are refused (including a caller-supplied
  `epsilon` key).
- The record enforces status/evidence consistency at construction: a
  hand-built `VERIFIED` record without epsilon, with an upper bound
  that is not exactly `empirical_risk + epsilon`, or a judge record
  without margin, is refused before any gate sees it.
- Registries refuse duplicate names and refuse to be empty: an empty
  registry verifies nothing and cannot pass by having no unverified
  members.

## Limits

The gate checks the arithmetic and the presence of a capacity
statement. It cannot check that a declared VC dimension or Rademacher
complexity honestly describes the trained component; that declaration
is the component owner's claim, now stated in a form a reviewer can
attack, instead of hidden behind an accuracy number.
