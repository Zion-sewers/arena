"""Generalization guarantee demo (arena#54).

Three components, one registry: a router with a VC bound verifies, a
judge with a margin bound verifies, and a scorer with perfect test
accuracy but no capacity statement stays UNVERIFIED. The registry
gate refuses the set until the scorer states a bound.
"""

from __future__ import annotations

import sys

from agenteval_bench.generalization import (
    BoundSpec,
    LearnedComponent,
    assess_registry,
)


def main() -> int:
    components = (
        LearnedComponent(
            name="router-a",
            kind="router",
            n_train=1_000_000,
            empirical_risk=0.05,
            bound=BoundSpec(kind="vc_dimension", dimension=50, loss_kind="binary_0_1"),
            test_accuracy=0.94,
        ),
        LearnedComponent(
            name="judge-a",
            kind="judge",
            n_train=50_000,
            empirical_risk=0.08,
            bound=BoundSpec(kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.2),
            test_accuracy=0.91,
        ),
        LearnedComponent(
            name="scorer-unbound",
            kind="scorer",
            n_train=500,
            empirical_risk=0.0,
            test_accuracy=1.0,
        ),
    )
    report = assess_registry(components)
    print(report.summary())
    by_name = {record.name: record for record in report.records}
    assert by_name["router-a"].status == "verified"
    assert by_name["judge-a"].status == "verified"
    assert by_name["scorer-unbound"].status == "unverified", (
        "perfect test accuracy without a capacity bound must not verify"
    )
    assert report.all_verified is False
    print("generalization demo: all expectations hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
