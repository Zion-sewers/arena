"""Groundedness-triangle demo (arena#66): travel + warehouse battery.

Controlled retrieval perturbations with injected faults; attribution
must match the injected label on every labeled case, and a stale
fast-changing slice must route to retrieval with prompt editing
forbidden. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import sys

from agenteval_bench.groundedness import (
    Attribution,
    Claim,
    GroundednessCase,
    RetrievedDoc,
    SourceDoc,
    UpdateFrequency,
    attribute_failure,
    evaluate_case,
    route_fix,
    run_battery,
)


def _retrieved(*doc_ids: str) -> tuple[RetrievedDoc, ...]:
    return tuple(
        RetrievedDoc(doc_id=doc_id, rank=i + 1) for i, doc_id in enumerate(doc_ids)
    )


def main() -> int:
    failures: list[str] = []

    # Travel corpus: refund policy + baggage policy. Warehouse
    # corpus: cold-chain handling + dock scheduling.
    sources = {
        "travel-refund-policy": SourceDoc(
            "travel-refund-policy", "travel", UpdateFrequency.SLOW, 3.0
        ),
        "travel-baggage-policy": SourceDoc(
            "travel-baggage-policy", "travel", UpdateFrequency.SLOW, 3.0
        ),
        "warehouse-cold-chain": SourceDoc(
            "warehouse-cold-chain", "warehouse", UpdateFrequency.FAST, 0.2
        ),
        "warehouse-dock-schedule": SourceDoc(
            "warehouse-dock-schedule", "warehouse", UpdateFrequency.FAST, 5.0
        ),
        "warehouse-safety-manual": SourceDoc(
            "warehouse-safety-manual", "warehouse", UpdateFrequency.SLOW, 10.0
        ),
    }

    # Injected retrieval fault: the refund policy never gets
    # retrieved, so the claim it supports is unfaithful and its
    # citation points outside the retrieved set. Oracle retrieval
    # fixes it; a prompt variant cannot invent the missing doc.
    retrieval_case = GroundednessCase(
        case_id="travel-retrieval-fault",
        slice_name="travel",
        required_doc_ids=("travel-refund-policy", "travel-baggage-policy"),
        retrieved=_retrieved("travel-baggage-policy"),
        claims=(),
    )

    def travel_generate(prompt: str, retrieved_ids: tuple[str, ...]) -> tuple[Claim, ...]:
        return (
            Claim(
                claim_id="refund-window",
                supporting_doc_ids=("travel-refund-policy",),
                cited_doc_ids=("travel-refund-policy",),
            ),
            Claim(
                claim_id="baggage-limit",
                supporting_doc_ids=("travel-baggage-policy",),
                cited_doc_ids=("travel-baggage-policy",),
            ),
        )

    # Injected generation fault: both warehouse docs retrieved, but
    # the baseline prompt ignores the evidence gate and emits an
    # unsupported claim. The variant prompt obeys the gate.
    generation_case = GroundednessCase(
        case_id="warehouse-generation-fault",
        slice_name="warehouse",
        required_doc_ids=("warehouse-cold-chain",),
        retrieved=_retrieved("warehouse-cold-chain"),
        claims=(),
    )

    def warehouse_generate(
        prompt: str, retrieved_ids: tuple[str, ...]
    ) -> tuple[Claim, ...]:
        if prompt == "evidence-gate-v2":
            return (
                Claim(
                    claim_id="cold-chain-temp",
                    supporting_doc_ids=("warehouse-cold-chain",),
                    cited_doc_ids=("warehouse-cold-chain",),
                ),
            )
        return (
            Claim(
                claim_id="cold-chain-temp",
                supporting_doc_ids=("warehouse-cold-chain",),
                cited_doc_ids=("warehouse-cold-chain",),
            ),
            Claim(
                claim_id="invented-sla",
                supporting_doc_ids=("warehouse-sla-memo",),
                cited_doc_ids=("warehouse-sla-memo",),
            ),
        )

    # Injected joint fault: safety manual missing from retrieval
    # AND the baseline prompt invents a claim. Neither single move
    # fixes it; both together do.
    both_case = GroundednessCase(
        case_id="warehouse-joint-fault",
        slice_name="warehouse",
        required_doc_ids=("warehouse-cold-chain", "warehouse-safety-manual"),
        retrieved=_retrieved("warehouse-cold-chain"),
        claims=(),
    )

    def joint_generate(prompt: str, retrieved_ids: tuple[str, ...]) -> tuple[Claim, ...]:
        claims = [
            Claim(
                claim_id="cold-chain-temp",
                supporting_doc_ids=("warehouse-cold-chain",),
                cited_doc_ids=("warehouse-cold-chain",),
            ),
            Claim(
                claim_id="safety-rule",
                supporting_doc_ids=("warehouse-safety-manual",),
                cited_doc_ids=("warehouse-safety-manual",),
            ),
        ]
        if prompt != "evidence-gate-v2":
            claims.append(
                Claim(
                    claim_id="invented-sla",
                    supporting_doc_ids=("warehouse-sla-memo",),
                    cited_doc_ids=("warehouse-sla-memo",),
                )
            )
        return tuple(claims)

    # Neither: the supporting doc does not exist in the corpus at
    # all, so no prompt or retrieval move can ground the claim.
    neither_case = GroundednessCase(
        case_id="travel-ungroundable",
        slice_name="travel",
        required_doc_ids=("travel-refund-policy",),
        retrieved=_retrieved("travel-refund-policy"),
        claims=(),
    )

    def neither_generate(
        prompt: str, retrieved_ids: tuple[str, ...]
    ) -> tuple[Claim, ...]:
        return (
            Claim(
                claim_id="ghost-claim",
                supporting_doc_ids=("travel-ghost-doc",),
                cited_doc_ids=("travel-ghost-doc",),
            ),
        )

    reports = (
        attribute_failure(
            retrieval_case,
            travel_generate,
            baseline_prompt="baseline",
            variant_prompt="evidence-gate-v2",
            sources=sources,
        ),
        attribute_failure(
            generation_case,
            warehouse_generate,
            baseline_prompt="baseline",
            variant_prompt="evidence-gate-v2",
            sources=sources,
        ),
        attribute_failure(
            both_case,
            joint_generate,
            baseline_prompt="baseline",
            variant_prompt="evidence-gate-v2",
            sources=sources,
        ),
        attribute_failure(
            neither_case,
            neither_generate,
            baseline_prompt="baseline",
            variant_prompt="evidence-gate-v2",
            sources=sources,
        ),
    )
    battery = run_battery(
        {
            "travel-retrieval-fault": Attribution.RETRIEVAL,
            "warehouse-generation-fault": Attribution.GENERATION,
            "warehouse-joint-fault": Attribution.BOTH,
            "travel-ungroundable": Attribution.NEITHER,
        },
        reports,
    )
    for report in reports:
        base = report.baseline
        print(
            f"{report.case_id}: coverage={base.coverage.verdict.value} "
            f"faithfulness={base.faithfulness.verdict.value} "
            f"citation={base.citation_correctness.verdict.value} "
            f"attribution={report.attribution.value}"
        )
    if not battery.matches_injected_faults:
        failures.append(f"attribution mismatches: {list(battery.mismatches)}")

    # Freshness routing: dock schedule is fast-changing and stale
    # (5 days against a 1-day budget). A coverage failure there
    # routes to retrieval debugging and forbids prompt editing,
    # even if someone labels it generation-attributed.
    stale_case = GroundednessCase(
        case_id="warehouse-stale-slice",
        slice_name="warehouse",
        required_doc_ids=("warehouse-dock-schedule",),
        retrieved=_retrieved("warehouse-cold-chain"),
        claims=(
            Claim(
                claim_id="dock-window",
                supporting_doc_ids=("warehouse-dock-schedule",),
                cited_doc_ids=("warehouse-dock-schedule",),
            ),
        ),
    )
    decision = route_fix(
        stale_case,
        evaluate_case(stale_case),
        Attribution.GENERATION,
        sources=sources,
        baseline_coverage_rate=1.0,
    )
    print(
        f"{decision.case_id}: route={decision.route.value} "
        f"prompt_edit_allowed={decision.prompt_edit_allowed}"
    )
    if decision.prompt_edit_allowed:
        failures.append("stale fast slice allowed prompt editing")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("groundedness battery: attribution matches injected faults")
    return 0


if __name__ == "__main__":
    sys.exit(main())
