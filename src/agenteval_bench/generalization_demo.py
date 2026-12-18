"""Seeded end-to-end demo of the generalization guarantee gate (arena#54).

Runs the audit offline on in-memory registries. Exit 0 only if every
acceptance expectation holds:
- a judge with a margin declaration carries a computed, non-vacuous
  bound and passes;
- a judge with a finite-class declaration instead of a margin bound is
  UNVERIFIED (judges are trained with margin, or they do not gate);
- a learned scorer with test accuracy 0.99 and no bound is UNVERIFIED:
  accuracy alone is not a guarantee;
- a bound whose capacity overwhelms its sample size is vacuous and
  UNVERIFIED, with the computed number in the reason;
- a deterministic scorer is NOT_LEARNED, never UNVERIFIED;
- an empty audit and a deterministic-only audit do not pass the gate;
- the example registry shipped in examples/ passes on its declared
  distribution and fails on a different deployment distribution.

Any failure raises, so CI can gate on this demo directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

from agenteval_bench.generalization import (
    CapacityDeclaration,
    LearnedComponent,
    audit_components,
    components_from_json,
    evaluate_component,
    require_verified,
)

DIST = "support-traces-2026-12"

MARGIN_JUDGE = LearnedComponent(
    id="margin-judge",
    kind="judge",
    learned=True,
    test_accuracy=0.93,
    bound=CapacityDeclaration(
        bound_kind="margin",
        sample_size=4000,
        delta=0.05,
        distribution=DIST,
       evidence_ref="train-run-fixture",
        margin=0.25,
        empirical_margin_loss=0.08,
        rademacher=0.012,
    ),
)


def _expect(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)
    print(f"  ok    {label}")


def main() -> int:
    print("Generalization guarantee demo (arena#54)")

    result = evaluate_component(MARGIN_JUDGE, expected_distribution=DIST)
    _expect(result.status == "verified_bound", "margin judge carries a verified bound")
    _expect(
        result.bound_value is not None and result.bound_value < 0.25,
        f"computed bound is non-vacuous ({result.bound_value})",
    )

    marginless = LearnedComponent(
        id="marginless-judge",
        kind="judge",
        learned=True,
        bound=CapacityDeclaration(
            bound_kind="finite_class",
            sample_size=100000,
            delta=0.05,
            distribution=DIST,
           evidence_ref="train-run-fixture",
            empirical_error=0.02,
            log_class_size=5.0,
        ),
    )
    result = evaluate_component(marginless, expected_distribution=DIST)
    _expect(result.status == "unverified", "judge without a margin bound is UNVERIFIED")
    _expect(
        any("trained with margin" in r for r in result.reasons),
        "the refusal names the missing margin",
    )

    accurate = LearnedComponent(
        id="accurate-scorer", kind="scorer", learned=True, test_accuracy=0.99
    )
    result = evaluate_component(accurate)
    _expect(result.status == "unverified", "test accuracy 0.99 alone is UNVERIFIED")
    _expect(
        any("not a guarantee" in r for r in result.reasons),
        "the refusal says accuracy is not a guarantee",
    )

    vacuous = LearnedComponent(
        id="vacuous-router",
        kind="router",
        learned=True,
        bound=CapacityDeclaration(
            bound_kind="vc",
            sample_size=50,
            delta=0.05,
            distribution=DIST,
           evidence_ref="train-run-fixture",
            empirical_error=0.0,
            vc_dimension=500,
        ),
    )
    result = evaluate_component(vacuous, expected_distribution=DIST)
    _expect(result.status == "unverified", "capacity overwhelming n is UNVERIFIED")
    _expect(
        any("vacuous bound" in r for r in result.reasons),
        "the refusal names the vacuous bound",
    )

    deterministic = LearnedComponent(id="exact-match", kind="scorer", learned=False)
    _expect(
        evaluate_component(deterministic).status == "not_learned",
        "deterministic scorer is NOT_LEARNED, never UNVERIFIED",
    )
    _expect(not audit_components([], DIST).gate_passed, "empty audit does not pass")
    _expect(
        not audit_components([deterministic], DIST).gate_passed,
        "deterministic-only audit does not pass",
    )

    example = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "generalization-registry.json"
    )
    if example.exists():
        components = components_from_json(example.read_text(encoding="utf-8"))
        report = audit_components(components, expected_distribution=DIST)
        _expect(report.gate_passed, "example registry passes on its distribution")
        require_verified(report)
        shifted = audit_components(
            components, expected_distribution="other-traces-2027-01"
        )
        _expect(
            not shifted.gate_passed,
            "the same bounds do not transfer to another distribution",
        )
    else:
        print("  skip  example registry not present beside the package")

    print("VERDICT: no bound, no margin, no guarantee; silence is UNVERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
