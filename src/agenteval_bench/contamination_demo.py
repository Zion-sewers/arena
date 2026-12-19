"""Seeded demo for the contamination triage pipeline (arena#74).

Seven scenarios, each asserted: clean PASS, exact overlap in a
high-risk slice BLOCKED, template near-duplicate in a gate-driving
suite BLOCKED, paraphrase overlap in a high-risk slice BLOCKED,
uncalibrated pipeline UNKNOWN (never a minted PASS), holdout used
for training BLOCKED, and low-risk near-duplicate reported without
blocking. The embedder here is a deterministic bag-of-words stand-in
for demonstration only; production callers inject their own model.
"""

from __future__ import annotations

from collections.abc import Sequence

from agenteval_bench.contamination import (
    EvalDoc,
    HoldoutRegistry,
    ReportStatus,
    ReviewedPair,
    SliceRisk,
    TrainDoc,
    calibrate_threshold,
    normalize_tokens,
    render_report_summary,
    run_contamination_pipeline,
)

DATASET = "support-assistant-v3"
BOILERPLATE = ("thank you for contacting support",)


# Demo-only concept embedder: synonyms collapse to one dimension, so a
# paraphrase with no shared tokens still lands on the same vector.
# Production callers inject their own embedding model.
SYNONYMS = {
    "confirm": "verify",
    "sharing": "releasing",
    "secrets": "codes",
}
STOPWORDS = {"before", "prior", "to", "the", "a", "an", "for", "on", "of"}


def concepts(text: str) -> set[str]:
    return {
        SYNONYMS.get(tok, tok)
        for tok in normalize_tokens(text)
        if tok not in STOPWORDS
    }


def lexical_embedder(texts: Sequence[str]) -> dict[str, tuple[float, ...]]:
    vocab = sorted({c for text in texts for c in concepts(text)})
    table: dict[str, tuple[float, ...]] = {}
    for text in texts:
        present = concepts(text)
        table[text] = tuple(1.0 if c in present else 0.0 for c in vocab)
    return table


def reviewed_sample() -> list[ReviewedPair]:
    return [
        ReviewedPair(
            "reset the password for account alpha using the email link",
            "reset the password for account beta using the email link",
            True,
        ),
        ReviewedPair(
            "refund the charge on invoice one to the original card",
            "refund the charge on invoice two to the original card",
            True,
        ),
        ReviewedPair(
            "reset the password for account alpha using the email link",
            "the weather in the harbor town is mild this week",
            False,
        ),
        ReviewedPair(
            "refund the charge on invoice one to the original card",
            "shipping labels print from the warehouse terminal",
            False,
        ),
    ]


def base_train() -> list[TrainDoc]:
    return [
        TrainDoc("tr-1", "how to reset your password from the settings page"),
        TrainDoc("tr-2", "tracking a parcel that left the depot on monday"),
        TrainDoc("tr-3", "changing the billing address on a family plan"),
    ]


def base_eval() -> list[EvalDoc]:
    return [
        EvalDoc(
            "ev-1", "verify identity before releasing account recovery codes",
            "identity-verification", SliceRisk.HIGH, "release-gate",
            gate_driving=True,
        ),
        EvalDoc(
            "ev-2", "explain the difference between the two shipping speeds",
            "general-questions", SliceRisk.LOW, "release-gate",
            gate_driving=True,
        ),
    ]


def registry_with_holdout(eval_docs: Sequence[EvalDoc]) -> HoldoutRegistry:
    registry = HoldoutRegistry()
    gate_items = [d for d in eval_docs if d.gate_driving]
    if gate_items:
        registry.register(
            gate_items[0].suite, 1, gate_items,
            "initial holdout for the release gate suite",
        )
    return registry


def run_demo() -> int:
    calibration = calibrate_threshold(reviewed_sample(), DATASET, BOILERPLATE)
    print(
        f"calibrated near-duplicate threshold {calibration.threshold:.4f} "
        f"on {calibration.sample_size} reviewed pairs "
        f"(F1 {calibration.f1:.4f}); no global constant"
    )

    def run(
        train: list[TrainDoc],
        eval_docs: list[EvalDoc],
        *,
        calibrated: bool = True,
        registry: HoldoutRegistry | None = None,
    ) -> ReportStatus:
        texts = [d.text for d in train] + [d.text for d in eval_docs]
        table = lexical_embedder(texts)
        report = run_contamination_pipeline(
            train, eval_docs, DATASET,
            calibration=calibration if calibrated else None,
            boilerplate=BOILERPLATE,
            embedder=lambda text: table[text],
            paraphrase_threshold=0.99,
            holdouts=registry if registry is not None
            else registry_with_holdout(eval_docs),
        )
        print(render_report_summary(report))
        print()
        return report.status

    train, eval_docs = base_train(), base_eval()

    print("== clean corpus: PASS ==")
    assert run(train, eval_docs) is ReportStatus.PASS

    print("== exact overlap in high-risk slice: BLOCKED ==")
    leaked = train + [TrainDoc("tr-x", eval_docs[0].text)]
    assert run(leaked, eval_docs) is ReportStatus.BLOCKED

    print("== template near-duplicate in gate suite: BLOCKED ==")
    template_eval = [
        EvalDoc(
            "ev-t", "reset the password for account gamma using the email link",
            "account-recovery", SliceRisk.LOW, "release-gate",
            gate_driving=True,
        )
    ]
    template_train = train + [
        TrainDoc(
            "tr-t", "reset the password for account delta using the email link"
        )
    ]
    assert run(template_train, template_eval) is ReportStatus.BLOCKED

    print("== paraphrase overlap in high-risk slice: BLOCKED ==")
    paraphrase_train = train + [
        TrainDoc(
            "tr-p",
            "confirm identity prior to sharing account recovery secrets",
        )
    ]
    assert run(paraphrase_train, eval_docs) is ReportStatus.BLOCKED

    print("== uncalibrated pipeline: UNKNOWN, never PASS ==")
    assert run(train, eval_docs, calibrated=False) is ReportStatus.UNKNOWN

    print("== holdout item used for training: BLOCKED ==")
    registry = registry_with_holdout(eval_docs)
    poisoned = train + [TrainDoc("ev-1", "unrelated training text here")]
    assert run(poisoned, eval_docs, registry=registry) is ReportStatus.BLOCKED

    print("== low-risk near-duplicate: reported, not blocking ==")
    low_eval = [
        EvalDoc(
            "ev-low",
            "reset the password for account gamma using the email link",
            "general-questions", SliceRisk.LOW, "exploratory",
        )
    ]
    low_train = [
        TrainDoc(
            "tr-low", "reset the password for account delta using the email link"
        )
    ]
    assert run(low_train, low_eval) is ReportStatus.PASS

    print("contamination demo: all seven scenarios as expected")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_demo())
