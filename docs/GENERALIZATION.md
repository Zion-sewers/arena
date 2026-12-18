# GENERALIZATION.md — a bound for every learned component

Executable form: `src/agenteval_bench/generalization.py`, CLI
`src/agenteval_bench/generalization_cli.py`, demo
`src/agenteval_bench/generalization_demo.py`, tests
`tests/test_generalization.py`, example registry
`examples/generalization-registry.json`.

## Run it

```bash
PYTHONPATH=src python -m agenteval_bench.generalization_cli \
    examples/generalization-registry.json \
    --distribution support-traces-2026-12
# exit 0 = gate passed, 2 = an UNVERIFIED component (named), 1 = unusable registry
PYTHONPATH=src python -m agenteval_bench.generalization_demo
```

With `--inventory inventory.json` (a JSON object mapping every shipped
component id to its kind, for judges the judge registry's ids), omission
from the registry, relabelling a judge as a scorer, declaring a judge
deterministic, and registry drift are all UNVERIFIED: the gate checks
completeness against what ships, not only what it is shown.

## The trap

A learned component (router, judge, scorer) is a claim about unseen
data. Empirical risk converges uniformly only with a capacity bound:
sample size plus capacity plus confidence. "Test accuracy 0.99" is a
point estimate on one set; it says nothing uniform over the class the
component was selected from, and selection over a large class is
exactly how a flattering test number is manufactured. No bound means
the claim is UNVERIFIED, whatever the accuracy says.

Source: van de Geer, *Empirical Processes in M-Estimation* (catalog
G.23, unscanned copy, INSPIRED). The bound forms implemented are the
standard textbook ones, stated with constants in the module docstring;
nothing rests on the unscanned source's specifics.

## Rules

- Every learned component declares a bound: `sample_size`,
  `delta` in (0, 0.5), a named `distribution`, an `evidence_ref`
  naming the training run / dataset the inputs came from, and one capacity:
  `log_class_size` (ln|H|, finite class), `vc_dimension`, or a margin
  declaration (`margin` gamma, `empirical_margin_loss`, `rademacher`).
  The bound value is computed by the module, never declared as a
  number, so a registry cannot state a flattering bound directly.
- Judges are trained with margin: a judge whose declaration is not a
  margin bound is UNVERIFIED even when another bound kind is stated
  and its computed value is small. The value is still reported.
- A learned component with no declaration is UNVERIFIED.
  `test_accuracy` is recorded in the registry and named in the refusal
  reason; it never changes the verdict.
- A vacuous bound (computed upper bound on true error >= 1) is
  UNVERIFIED, with the number in the reason. Capacity overwhelming
  sample size guarantees nothing, and the report says by how much.
- A bound is about one distribution. Auditing against a different
  deployment distribution (`expected_distribution`) makes every
  mismatched declaration UNVERIFIED: bounds do not transfer under
  shift, and the module does not pretend otherwise.
- A deterministic component is `not_learned`, never UNVERIFIED. Exact
  matchers have nothing to bound; labelling them unverified would
  misrepresent the mechanism and drown the real holes.
- The audit gate passes only when at least one learned component
  exists and every learned component is `verified_bound`. An empty or
  deterministic-only audit does not pass. `require_verified` refuses a
  failing audit and names the unverified components.
- `required_sample_size` inverts the finite-class and VC deviation
  terms exactly (smallest sufficient n). Margin inversion is refused:
  the declared Rademacher complexity scales with n, so inverting at a
  fixed R would invent a sample size the declaration does not support.

## Registry format

A JSON document: a mapping with a `components` list, or a bare list.
Each entry carries `id`, `kind` (`router` / `judge` / `scorer`),
`learned` (bool), and optionally `bound` and `test_accuracy`. The
loader fails closed: duplicate ids, unknown keys, a missing required
field, a declaration carrying two capacities, or `delta >= 0.5` all
raise, so a typo cannot silently become an unbound component.

```json
{"components": [
  {"id": "margin-judge", "kind": "judge", "learned": true,
   "bound": {"bound_kind": "margin", "sample_size": 4000, "delta": 0.05,
             "distribution": "support-traces-2026-12",
             "evidence_ref": "train-run-2026-12-01/judge-margin",
             "margin": 0.25,
             "empirical_margin_loss": 0.08, "rademacher": 0.012}},
  {"id": "exact-match-scorer", "kind": "scorer", "learned": false}
]}
```

## Coverage boundary

Declaration inputs (n, capacity, empirical error, Rademacher
complexity) are declared by the component owner, not measured here:
arena has no training transport, and judges are external models
allocated by `judges.py`, not trained in this repo. What the gate
enforces is that the claim is stated in checkable form, computed
honestly, and refused when absent, margin-less, vacuous, or measured
on the wrong distribution. The CLI plus `--inventory` is the enforcement point a caller runs in
CI over its real registry; wiring the audit into judge allocation
itself (allocate only judges with a verified margin bound) remains a
named follow-up. The demo is covered by
`tests/test_generalization.py::test_demo_main`; adding it as an
explicit CI demo step is left to a CI-touching change.
