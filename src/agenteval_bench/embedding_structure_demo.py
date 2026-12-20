"""Seeded end-to-end demo of the embedding structure battery (arena#93).

Exit 0 only if every expectation holds:
- two distinct synthetic embedding sources PASS both axes, reported
  per axis with no blended headline;
- a concrete injected-hubness model FAILs the geometric axis
  (hubness and anisotropy by name) while recall@1 over exact-match
  queries for every item stays 1.0;
- a concrete relation-collapse model (negation at paraphrase
  distance) FAILs the relation axis while recall@1 stays 1.0;
- a model with no relation probes is UNMEASURED on that axis,
  never a vacuous PASS.

The synthetic sources are labeled as such: they prove gate
mechanics, not any real embedding model's quality. Any failure
raises, so CI can gate on this demo directly.
"""

from __future__ import annotations

import sys
from dataclasses import replace

from agenteval_bench.embedding_structure import (
    Axis,
    CheckKind,
    RecallQuery,
    Verdict,
    collapse_relation,
    evaluate_model,
    inject_hubness,
    recall_at_k,
    run_battery,
    synthetic_model,
)


def main() -> int:
    healthy_a = synthetic_model("synthetic-a-seed7", seed=7)
    healthy_b = synthetic_model("synthetic-b-seed11", seed=11)
    battery = run_battery((healthy_a, healthy_b))
    print(battery.summary())
    for report in battery.models:
        assert report.geometric_verdict is Verdict.PASS, report.summary()
        assert report.relation_verdict is Verdict.PASS, report.summary()
    assert battery.flagged(Axis.GEOMETRIC) == ()
    assert battery.flagged(Axis.RELATION) == ()

    hubbed = inject_hubness(healthy_a, "filler-00")
    collapsed = collapse_relation(healthy_a)
    corrupted = run_battery((hubbed, collapsed))
    print(corrupted.summary())

    hub_report, collapse_report = corrupted.models
    assert hub_report.geometric_verdict is Verdict.FAIL, hub_report.summary()
    hubness = hub_report.check(CheckKind.HUBNESS)
    assert hubness is not None and hubness.verdict is Verdict.FAIL, hub_report.summary()
    anisotropy = hub_report.check(CheckKind.ANISOTROPY)
    assert anisotropy is not None and anisotropy.verdict is Verdict.FAIL, hub_report.summary()

    assert collapse_report.relation_verdict is Verdict.FAIL, collapse_report.summary()
    relation = collapse_report.check(CheckKind.PARAPHRASE_NEGATION)
    assert relation is not None and relation.verdict is Verdict.FAIL, collapse_report.summary()
    assert collapse_report.geometric_verdict is Verdict.PASS, collapse_report.summary()

    # The blindness claim, executable: pure recall@1 passes both
    # corrupted models on exact-match queries for every item.
    for model in (healthy_a, hubbed, collapsed):
        queries = tuple(
            RecallQuery(f"q-{item.item_id}", item.vector, (item.item_id,))
            for item in model.items
        )
        recall = recall_at_k(model, queries, k=1)
        print(f"{model.name}: recall@1={recall:.3f}")
        assert recall == 1.0, model.name

    unprobed = evaluate_model(
        replace(healthy_a, name="synthetic-a-unprobed", relation_probes=(), analogy_probes=())
    )
    print(unprobed.summary())
    assert unprobed.relation_verdict is Verdict.UNMEASURED, unprobed.summary()
    assert unprobed.geometric_verdict is Verdict.PASS, unprobed.summary()

    print("embedding structure demo: all expectations hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
