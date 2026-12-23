# Generalization guarantee gate

Issue: arena#54. Module: `src/agenteval_bench/generalization.py`.
Demo: `PYTHONPATH=src python -m agenteval_bench.generalization_demo`.
CLI: `agenteval-bench generalization --registry <file.json>` grades a
registry file (see `examples/generalization-registry.json`), exit 0
when every component verifies, 2 when an UNVERIFIED component is
present, 1 on unusable input.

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
- one capacity statement with its loss scope declared in the type:
  VC dimension with `loss_kind=binary_0_1`, empirical Rademacher
  complexity of the loss class with `loss_kind=loss_class`, or a
  margin/radius pair with `loss_kind=margin_loss_at_gamma` and
  empirical risk measured as margin loss at gamma. A bound whose
  declared loss kind contradicts its premise is refused at
  construction, at every seam.
- judges additionally declare a training margin at scale: margin
  gamma against a data radius, ratio at or above the policy floor
  (default 0.01). A negligible margin is not trained with margin.

The gate computes the generalization gap epsilon from those inputs.
The caller never supplies epsilon, so a component cannot declare its
own bound into existence. Verdicts:

- `VERIFIED`: epsilon computed, within the policy ceiling
  (`max_gap`, default 0.10 at confidence 0.95), and
  `empirical_risk + epsilon` within the risk ceiling
  (`max_risk_upper_bound`, default 0.35), so the stamp never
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
  `epsilon = sqrt(8/n * (d * ln(2en/d) + ln(4/delta)))`, the
  two-sided uniform-convergence bound for 0-1 loss over a binary-valued class (graded scorers need pseudo-dimension, not VC dimension), Shalev-Shwartz
  and Ben-David, Understanding Machine Learning, Theorem 6.11 with
  the Sauer growth bound. With probability at least `1 - delta`,
  the sup over the class of |risk - empirical risk| is at most
  epsilon.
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

## Where capacity numbers come from

Honest answer first: for a prompted LLM judge there is usually no
defensible VC dimension, and inventing one converts the gate into a
stamp for fiction. The usable paths, in order:

- Margin bound for a trained scorer or judge head: measure the
  margin distribution on training data, state gamma at a stated
  quantile, radius from the embedding norms, and empirical risk as
  the margin loss at gamma. This is the one capacity statement an
  arena component can usually measure rather than assert.
- Rademacher complexity of the loss class, estimated by Monte Carlo
  over Rademacher draws on the training sample, when the component
  is a trained model over a fixed representation.
- VC dimension only for hypothesis classes with a known dimension
  (linear heads, small trees), never for a foundation model.
- None of the above available: declare no bound. The component
  grades UNVERIFIED, which is the correct label, and `required_n`
  plus the reason string state what evidence would change it.
  UNVERIFIED is a finding about the evidence, not a ban on use; it
  means the component's scores must not gate releases on a
  generalization claim nobody has bounded.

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
same distribution, samples are independent (duplicated or
correlated cases inflate n), and the capacity statement accounts
for model selection and hyperparameter search, which consume
capacity the declared bound must include. Under drift the premise
fails silently. A registry of k established verified components each at delta
carries a family-wise failure probability up to k * delta; the
registry summary prints the union-bound family confidence over
established verified members only, with shape-only and unverified
members excluded and named, so the headline never reads as
certainty and never reclaims confidence a shape-only bound
withholds. The report retains its assessing policy end to end:
`all_verified`, the summary, and `to_dict` all gate and report
under that policy, including `allow_margin_shape_only`. The margin bound is shape-only
(absorbed constants): records carry a machine-readable
`bound_shape_only` marker, and a policy can refuse to gate on it
with `allow_margin_shape_only=False`. Re-derivation proves the
record's arithmetic follows from its declared bound; it does not
prove provenance, and no record is bound to a training run.
