"""Tests for the contamination triage pipeline (arena#74)."""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.contamination import (
    ContaminationError,
    EvalDoc,
    HoldoutRegistry,
    OverlapTier,
    ReportStatus,
    ReviewedPair,
    Severity,
    SliceRisk,
    TrainDoc,
    calibrate_threshold,
    case_from_json,
    content_hash,
    normalized_similarity,
    render_report_summary,
    run_contamination_pipeline,
)

DATASET = "support-assistant-v3"


def calibration():
    return calibrate_threshold(
        [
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
        ],
        DATASET,
    )


def embedder_for(texts):
    vocab = sorted({tok for text in texts for tok in text.lower().split()})
    table = {
        text: tuple(1.0 if tok in text.lower().split() else 0.0 for tok in vocab)
        for text in texts
    }
    return lambda text: table[text]


def clean_train():
    return [
        TrainDoc("tr-1", "how to reset your password from the settings page"),
        TrainDoc("tr-2", "tracking a parcel that left the depot on monday"),
    ]


def clean_eval():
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


def registry(eval_docs):
    reg = HoldoutRegistry()
    gate = [d for d in eval_docs if d.gate_driving]
    if gate:
        reg.register(gate[0].suite, 1, gate, "initial holdout")
    return reg


def run(train, eval_docs, **kwargs):
    kwargs.setdefault("calibration", calibration())
    if "embedder" not in kwargs:
        texts = [d.text for d in train] + [d.text for d in eval_docs]
        kwargs["embedder"] = embedder_for(texts)
        kwargs.setdefault("paraphrase_threshold", 0.99)
    kwargs.setdefault("holdouts", registry(eval_docs))
    return run_contamination_pipeline(train, eval_docs, DATASET, **kwargs)


# --- calibration: threshold from a reviewed sample, never a constant ---


def test_calibration_uses_reviewed_sample_not_constant():
    cal = calibration()
    assert cal.sample_size == 4
    assert cal.positives == 2 and cal.negatives == 2
    assert cal.f1 == 1.0
    assert 0.0 < cal.threshold < 1.0
    assert cal.dataset_id == DATASET


def test_calibration_refuses_single_class_sample():
    with pytest.raises(ContaminationError, match="both duplicate"):
        calibrate_threshold(
            [ReviewedPair("same text here", "same text here", True)], DATASET
        )
    with pytest.raises(ContaminationError, match="both duplicate"):
        calibrate_threshold(
            [ReviewedPair("alpha beta", "gamma delta", False)], DATASET
        )


def test_uncalibrated_pipeline_is_unknown_never_pass():
    report = run(clean_train(), clean_eval(), calibration=None)
    assert report.status is ReportStatus.UNKNOWN
    assert report.progression_blocked
    assert any("not run" in r for r in report.unknown_reasons)


def test_calibration_for_other_dataset_does_not_transfer():
    other = calibrate_threshold(
        [
            ReviewedPair("a b c d", "a b c e", True),
            ReviewedPair("a b c d", "w x y z", False),
        ],
        "other-dataset",
    )
    report = run(clean_train(), clean_eval(), calibration=other)
    assert report.status is ReportStatus.UNKNOWN
    assert report.calibration is None


# --- exact tier ---


def test_clean_corpus_passes():
    report = run(clean_train(), clean_eval())
    assert report.status is ReportStatus.PASS
    assert not report.progression_blocked
    assert report.findings == ()
    assert report.blocking_overlap_rate == 0.0


def test_exact_overlap_high_risk_blocks():
    train = clean_train() + [TrainDoc("tr-x", clean_eval()[0].text)]
    report = run(train, clean_eval())
    assert report.status is ReportStatus.BLOCKED
    exact = [f for f in report.findings if f.tier is OverlapTier.EXACT]
    assert len(exact) == 1
    assert exact[0].severity is Severity.HIGH
    assert exact[0].blocking


def test_exact_overlap_low_risk_still_blocks():
    low = [
        EvalDoc("ev-low", "some low risk eval text", "general",
                SliceRisk.LOW, "exploratory")
    ]
    report = run([TrainDoc("tr-1", "some low risk eval text")], low,
                 holdouts=HoldoutRegistry())
    assert report.status is ReportStatus.BLOCKED


def test_case_difference_is_not_exact_but_near_duplicate():
    eval_docs = clean_eval()
    train = clean_train() + [TrainDoc("tr-x", eval_docs[0].text.upper())]
    report = run(train, eval_docs)
    tiers = {f.tier for f in report.findings}
    assert OverlapTier.EXACT not in tiers
    assert OverlapTier.NEAR_DUPLICATE in tiers
    assert report.status is ReportStatus.BLOCKED


def test_content_hash_line_endings_only():
    assert content_hash("a\nb") == content_hash("a\r\nb")
    assert content_hash("a b") != content_hash("a  b")


# --- near-duplicate tier ---


def test_template_reuse_in_gate_suite_blocks():
    eval_docs = [
        EvalDoc("ev-t", "reset the password for account gamma using the email link",
                "account-recovery", SliceRisk.LOW, "release-gate",
                gate_driving=True)
    ]
    train = [TrainDoc(
        "tr-t", "reset the password for account delta using the email link")]
    report = run(train, eval_docs)
    assert report.status is ReportStatus.BLOCKED
    assert report.findings[0].tier is OverlapTier.NEAR_DUPLICATE
    assert report.findings[0].severity is Severity.HIGH


def test_low_risk_near_duplicate_reported_not_blocking():
    eval_docs = [
        EvalDoc("ev-t", "reset the password for account gamma using the email link",
                "general", SliceRisk.LOW, "exploratory")
    ]
    train = [TrainDoc(
        "tr-t", "reset the password for account delta using the email link")]
    report = run(train, eval_docs, holdouts=HoldoutRegistry())
    assert report.status is ReportStatus.PASS
    assert len(report.findings) == 1
    assert not report.findings[0].blocking
    assert report.findings[0].severity is Severity.MEDIUM


def test_boilerplate_stripping_changes_similarity():
    boiler = ("thank you for contacting support",)
    left = "thank you for contacting support reset password alpha"
    right = "thank you for contacting support shipping parcel monday"
    assert normalized_similarity(left, right, boiler) < normalized_similarity(
        left, right
    )


def test_similarity_bounds():
    assert normalized_similarity("a b c", "a b c") == 1.0
    assert normalized_similarity("a b c", "x y z") == 0.0
    assert normalized_similarity("", "x") == 0.0


# --- paraphrase tier ---


def test_paraphrase_high_risk_blocks():
    train = clean_train() + [
        TrainDoc("tr-p", "confirm identity prior to sharing recovery secrets")
    ]
    eval_docs = clean_eval()
    vectors = {
        train[0].text: (0.0, 0.0, 1.0),
        train[1].text: (0.0, 1.0, 0.0),
        train[2].text: (1.0, 0.0, 0.0),
        eval_docs[0].text: (1.0, 0.0, 0.0),
        eval_docs[1].text: (0.0, 1.0, 1.0),
    }
    report = run(
        train, eval_docs,
        embedder=lambda text: vectors[text], paraphrase_threshold=0.9,
    )
    paraphrase = [f for f in report.findings if f.tier is OverlapTier.PARAPHRASE]
    assert len(paraphrase) == 1
    assert paraphrase[0].blocking
    assert report.status is ReportStatus.BLOCKED


def test_paraphrase_not_run_on_low_risk_non_gate():
    eval_docs = [
        EvalDoc("ev-low", "low risk eval text about shipping", "general",
                SliceRisk.LOW, "exploratory")
    ]
    train = [TrainDoc("tr-1", "completely different training words here")]
    report = run(
        train, eval_docs, holdouts=HoldoutRegistry(),
        embedder=lambda text: (1.0, 0.0), paraphrase_threshold=0.5,
    )
    assert report.findings == ()
    assert report.status is ReportStatus.PASS


def test_missing_embedder_for_high_risk_is_unknown():
    report = run(clean_train(), clean_eval(), embedder=None)
    assert report.status is ReportStatus.UNKNOWN
    assert any("paraphrase tier not run" in r for r in report.unknown_reasons)


def test_embedder_without_explicit_threshold_refused():
    with pytest.raises(ContaminationError, match="paraphrase_threshold"):
        run_contamination_pipeline(
            clean_train(), clean_eval(), DATASET,
            calibration=calibration(),
            embedder=lambda text: (1.0,),
            holdouts=registry(clean_eval()),
        )


def test_bad_embedder_output_refused():
    for bad in [(float("nan"),), (0.0,)]:
        with pytest.raises(ContaminationError):
            run(
                clean_train(), clean_eval(),
                embedder=lambda text, v=bad: v, paraphrase_threshold=0.5,
            )
    # Dimension mismatch between train and eval vectors.
    with pytest.raises(ContaminationError):
        run(
            clean_train(), clean_eval(),
            embedder=lambda text: (1.0,) if "verify" in text else (1.0, 0.0),
            paraphrase_threshold=0.5,
        )


# --- holdouts ---


def test_gate_suite_without_holdout_is_unknown():
    report = run(clean_train(), clean_eval(), holdouts=HoldoutRegistry())
    assert report.status is ReportStatus.UNKNOWN
    assert any("no versioned holdout" in r for r in report.unknown_reasons)


def test_holdout_refresh_requires_justification_and_new_version():
    reg = registry(clean_eval())
    with pytest.raises(ContaminationError, match="justification"):
        reg.register("release-gate", 2, clean_eval(), "  ")
    with pytest.raises(ContaminationError, match="increase strictly"):
        reg.register("release-gate", 1, clean_eval(), "again")
    split = reg.register(
        "release-gate", 2, clean_eval(), "new behavioral requirement: refunds"
    )
    assert split.version == 2
    assert [s.version for s in reg.history("release-gate")] == [1, 2]
    assert reg.latest("release-gate") is split


def test_holdout_item_in_training_blocks_by_id_and_content():
    reg = registry(clean_eval())
    by_id = run(
        clean_train() + [TrainDoc("ev-1", "unrelated words entirely")],
        clean_eval(), holdouts=reg,
    )
    assert by_id.status is ReportStatus.BLOCKED
    assert by_id.holdout_violations
    by_content = run(
        clean_train() + [TrainDoc("tr-new", clean_eval()[1].text)],
        clean_eval(), holdouts=reg,
    )
    assert by_content.status is ReportStatus.BLOCKED
    assert any("content matches" in v for v in by_content.holdout_violations)


def test_holdout_manifest_is_versioned_in_report():
    report = run(clean_train(), clean_eval())
    assert len(report.holdouts) == 1
    assert report.holdouts[0].version == 1
    payload = report.to_dict()
    assert payload["holdouts"][0]["digest"] == report.holdouts[0].digest


# --- report artifact ---


def test_report_is_versioned_and_deterministic():
    first = run(clean_train(), clean_eval())
    second = run(clean_train(), clean_eval())
    assert first.digest == second.digest
    payload = first.to_dict()
    assert payload["schema_version"] == "1.0"
    assert payload["report_digest"] == first.digest
    json.dumps(payload)  # artifact must serialize


def test_slice_summaries_are_per_slice():
    train = clean_train() + [TrainDoc("tr-x", clean_eval()[0].text)]
    report = run(train, clean_eval())
    by_slice = {s.slice_name: s for s in report.slices}
    assert by_slice["identity-verification"].blocking_findings == 1
    assert by_slice["general-questions"].findings == 0


def test_render_summary_mentions_status_and_calibration():
    text = render_report_summary(run(clean_train(), clean_eval()))
    assert "status: pass" in text
    assert "calibrated on 4 reviewed pairs" in text


# --- input validation ---


@pytest.mark.parametrize(
    "train,eval_docs",
    [
        ([], clean_eval()),
        (clean_train(), []),
        ([TrainDoc("tr-1", "x"), TrainDoc("tr-1", "y")], clean_eval()),
        ([TrainDoc("tr-1", "  ")], clean_eval()),
        (
            clean_train(),
            [EvalDoc("ev-1", "text", "", SliceRisk.LOW, "suite")],
        ),
    ],
)
def test_malformed_corpus_refused(train, eval_docs):
    with pytest.raises(ContaminationError):
        run_contamination_pipeline(train, eval_docs, DATASET)


# --- JSON case parsing ---


def case_payload():
    return {
        "dataset_id": DATASET,
        "train": [
            {"doc_id": "tr-1", "text": "how to reset your password",
             "embedding": [0.0, 1.0]},
        ],
        "eval": [
            {"doc_id": "ev-1", "text": "verify identity before recovery",
             "slice": "identity", "risk": "high", "suite": "release-gate",
             "gate_driving": True, "embedding": [1.0, 0.0]},
        ],
        "reviewed_pairs": [
            {"left_text": "reset the password for account alpha today",
             "right_text": "reset the password for account beta today",
             "is_duplicate": True},
            {"left_text": "reset the password for account alpha today",
             "right_text": "harbor weather is mild this week",
             "is_duplicate": False},
        ],
        "paraphrase_threshold": 0.9,
        "holdouts": [
            {"suite": "release-gate", "version": 1,
             "justification": "initial holdout", "item_ids": ["ev-1"]},
        ],
    }


def test_case_from_json_runs_clean():
    case = case_from_json(json.dumps(case_payload()))
    report = case.run()
    assert report.status is ReportStatus.PASS


def test_case_from_json_missing_embeddings_is_unknown_not_pass():
    payload = case_payload()
    del payload["train"][0]["embedding"]
    report = case_from_json(json.dumps(payload)).run()
    assert report.status is ReportStatus.UNKNOWN


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update({"surprise": 1}),
        lambda p: p["eval"][0].update({"risk": "critical"}),
        lambda p: p["eval"][0].update({"gate_driving": "yes"}),
        lambda p: p["holdouts"][0].update({"item_ids": ["nope"]}),
        lambda p: p["holdouts"][0].update({"version": True}),
        lambda p: p.update({"paraphrase_threshold": "high"}),
    ],
)
def test_case_from_json_strict(mutate):
    payload = case_payload()
    mutate(payload)
    with pytest.raises(ContaminationError):
        case_from_json(json.dumps(payload))


def test_case_from_json_invalid_json():
    with pytest.raises(ContaminationError, match="invalid JSON"):
        case_from_json("{not json")


# --- property: exact leakage can never pass ---


@settings(max_examples=50, deadline=None)
@given(
    text=st.text(
        alphabet=st.characters(min_codepoint=97, max_codepoint=122),
        min_size=5, max_size=60,
    ).filter(lambda t: t.strip())
)
def test_property_exact_leak_always_blocks(text):
    eval_docs = [
        EvalDoc("ev-1", text, "identity", SliceRisk.HIGH, "release-gate",
                gate_driving=True)
    ]
    train = [TrainDoc("tr-1", text)]
    report = run_contamination_pipeline(
        train, eval_docs, DATASET,
        calibration=calibration(),
        embedder=lambda _: (1.0,),
        paraphrase_threshold=0.99,
        holdouts=registry(eval_docs),
    )
    assert report.status is ReportStatus.BLOCKED
    assert any(f.tier is OverlapTier.EXACT for f in report.findings)


# --- critique round 1 regressions ---


def test_forged_calibration_refused():
    from agenteval_bench.contamination import ThresholdCalibration

    for kwargs in [
        {"threshold": 2.0, "sample_size": 0, "positives": 0, "negatives": 0},
        {"threshold": 0.9, "sample_size": 4, "positives": 4, "negatives": 0},
        {"threshold": 0.9, "sample_size": 5, "positives": 2, "negatives": 2},
        {"threshold": float("nan"), "sample_size": 2, "positives": 1,
         "negatives": 1},
    ]:
        with pytest.raises(ContaminationError):
            ThresholdCalibration(dataset_id=DATASET, f1=1.0, **kwargs)


def test_calibration_threshold_is_data_driven_not_constant():
    # Duplicate pairs at similarity 0.5: a constant-0.8 mutant fails here.
    cal = calibrate_threshold(
        [
            ReviewedPair("alpha beta gamma delta", "alpha beta epsilon zeta",
                         True),
            ReviewedPair("alpha beta gamma delta", "one two three four",
                         False),
        ],
        DATASET,
    )
    assert cal.threshold == pytest.approx(1 / 3)
    assert calibration().threshold == pytest.approx(0.8)


def test_calibration_boilerplate_mismatch_is_unknown():
    report = run(
        clean_train(), clean_eval(),
        boilerplate=("thank you for contacting support",),
    )
    assert report.status is ReportStatus.UNKNOWN
    assert any("boilerplate" in r for r in report.unknown_reasons)


def test_holdout_items_must_belong_to_gate_suite():
    reg = HoldoutRegistry()
    wrong = [
        EvalDoc("ev-x", "exploratory text", "general", SliceRisk.LOW,
                "exploratory")
    ]
    with pytest.raises(ContaminationError, match="does not belong"):
        reg.register("release-gate", 1, wrong, "token holdout")


def test_holdout_audit_covers_old_versions():
    reg = registry(clean_eval())
    reg.register("release-gate", 2, clean_eval()[1:],
                 "new behavioral requirement")
    # ev-1 was dropped from v2; training on it is still a violation.
    report = run(
        clean_train() + [TrainDoc("ev-1", "unrelated words entirely")],
        clean_eval(), holdouts=reg,
    )
    assert report.status is ReportStatus.BLOCKED
    assert any("v1" in v for v in report.holdout_violations)
    assert [h.version for h in report.holdouts] == [1, 2]


def test_unknown_report_has_no_measured_rate():
    report = run(clean_train(), clean_eval(), calibration=None)
    assert report.status is ReportStatus.UNKNOWN
    assert report.blocking_overlap_rate is None


def test_blocked_takes_precedence_over_unknown():
    train = clean_train() + [TrainDoc("tr-x", clean_eval()[0].text)]
    report = run(train, clean_eval(), calibration=None)
    assert report.status is ReportStatus.BLOCKED
    assert report.unknown_reasons  # missing measurement still visible


def test_digest_binds_measurement_config_and_risk_labels():
    base = run(clean_train(), clean_eval())
    other_threshold = run(
        clean_train(), clean_eval(),
        embedder=embedder_for(
            [d.text for d in clean_train() + clean_eval()]),
        paraphrase_threshold=0.5,
    )
    assert base.digest != other_threshold.digest
    relabeled = [
        EvalDoc(d.doc_id, d.text, d.slice_name, SliceRisk.LOW, d.suite,
                d.gate_driving)
        for d in clean_eval()
    ]
    assert run(clean_train(), relabeled).digest != base.digest


def test_non_ascii_near_duplicate_detected():
    eval_docs = [
        EvalDoc("ev-h", "איפוס סיסמה עבור חשבון אלפא באמצעות קישור דואל מאובטח היום",
                "account-recovery", SliceRisk.HIGH, "release-gate",
                gate_driving=True)
    ]
    train = [TrainDoc("tr-h", "איפוס סיסמה עבור חשבון ביתא באמצעות קישור דואל מאובטח היום")]
    report = run(train, eval_docs)
    assert report.status is ReportStatus.BLOCKED
    assert any(f.tier is OverlapTier.NEAR_DUPLICATE for f in report.findings)
    # Unrelated non-ASCII docs do not collapse to similarity 1.0.
    assert normalized_similarity("שלום עולם", "מזג אוויר נעים") == 0.0
