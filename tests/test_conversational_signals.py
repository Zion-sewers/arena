"""Conversational signal extraction enforcement (arena issue #60).

Adversarial controls: benign near-misses must not fire, distrust must not
become a correctness signal, edits must never be dropped, gate-triggering
signals must be exhaustive, and unsegmentable metrics must be flagged
incomplete instead of pooled.
"""

from __future__ import annotations

import json

import pytest

from agenteval_bench.conversational_signals import (
    SIGNAL_MAPPING,
    CheckPolicy,
    ComplaintCluster,
    Conversation,
    ExtractionResult,
    Role,
    SignalKind,
    SignalMapping,
    Turn,
    audit_extraction,
    conversations_from_json,
    extract_signals,
    segment_counts,
    to_eval_inputs,
)


def _conv(*turns: Turn, **kw: str) -> Conversation:
    defaults = {"user_id": "u1", "release": "r2", "prompt_version": "p7"}
    defaults.update(kw)
    return Conversation(conversation_id="c1", turns=turns, **defaults)


def _user(index: int, text: str) -> Turn:
    return Turn(index=index, role=Role.USER, text=text, timestamp="2026-12-18T10:00:00Z")


def _assistant(index: int, text: str, **kw: object) -> Turn:
    return Turn(
        index=index, role=Role.ASSISTANT, text=text,
        timestamp="2026-12-18T10:00:05Z", **kw,  # type: ignore[arg-type]
    )


def _kinds(conv: Conversation) -> list[SignalKind]:
    return [e.kind for e in extract_signals([conv]).events]


def test_all_seven_kinds_detected_with_provenance() -> None:
    conv = _conv(
        _user(0, "How do I reset my password?"),
        _assistant(1, "Go to settings and click", stopped_generation=True),
        _user(2, "No, I meant the admin password, not my own"),
        _user(3, "How do I reset the admin password for the workspace?"),
        _user(4, "How do I reset the admin password for the workspace exactly?"),
        _user(5, "You should also check the audit log"),
        _user(6, "Are you sure? Show me the sources"),
        _assistant(7, "The answer is 42", edited_text="The answer is 43"),
        _user(8, "This is useless, completely wrong answer"),
    )
    result = extract_signals([conv])
    assert {e.kind for e in result.events} == set(SignalKind)
    for event in result.events:
        assert event.conversation_id == "c1"
        assert event.user_id == "u1" and event.release == "r2"
        assert event.prompt_version == "p7" and event.time_bucket == "2026-12-18"
    complaint = [e for e in result.events if e.kind is SignalKind.COMPLAINT]
    assert complaint[0].cluster is ComplaintCluster.WRONG_ANSWER


def test_benign_near_misses_do_not_fire() -> None:
    conv = _conv(
        _user(0, "No problem, thanks for the help"),
        _assistant(1, "Are you sure you want me to delete that?"),
        _user(2, "Yes, and also check my calendar for Friday"),
    )
    kinds = _kinds(conv)
    assert SignalKind.ERROR_CORRECTION not in kinds
    assert SignalKind.DISTRUST_QUERY not in kinds  # assistant turn, not user
    # "also check" is a genuine action-correction marker by design.
    assert SignalKind.ACTION_CORRECTION in kinds


def test_distrust_is_not_error_correction() -> None:
    kinds = _kinds(_conv(_user(0, "Are you sure about that date?")))
    assert kinds == [SignalKind.DISTRUST_QUERY]
    mapping = SIGNAL_MAPPING[SignalKind.DISTRUST_QUERY]
    assert not mapping.can_trigger_gate


def test_rephrase_threshold_boundary() -> None:
    conv = _conv(
        _user(0, "book a flight to paris tomorrow morning please"),
        _user(1, "book a flight to paris tomorrow evening please"),
        _user(2, "what is the weather like in london today"),
    )
    rephrases = [e for e in extract_signals([conv]).events if e.kind is SignalKind.REPHRASE]
    assert [e.turn_index for e in rephrases] == [1]


def test_user_edit_becomes_preference_pair_never_dropped() -> None:
    conv = _conv(
        _user(0, "Summarize the report"),
        _assistant(1, "Revenue fell.", edited_text="Revenue rose 4%."),
    )
    result = extract_signals([conv])
    assert len(result.preference_pairs) == 1
    pair = result.preference_pairs[0]
    assert pair.query == "Summarize the report"
    assert pair.losing == "Revenue fell." and pair.winning == "Revenue rose 4%."
    assert audit_extraction([conv], result).ok
    # A tampered result that dropped the pair fails the audit by name.
    dropped = ExtractionResult(events=result.events, preference_pairs=(), conversation_count=1)
    audit = audit_extraction([conv], dropped)
    assert not audit.ok and "not preserved" in audit.findings[0]
    # An empty edit is refused at construction, not silently skipped.
    with pytest.raises(ValueError, match="dropped"):
        _assistant(2, "x", edited_text="  ")


def test_gate_triggering_signal_requires_exhaustive_checking() -> None:
    with pytest.raises(ValueError, match="exhaustive"):
        SignalMapping(
            kind=SignalKind.ERROR_CORRECTION,
            eval_metric="m",
            gate_input="g",
            check_policy=CheckPolicy.SPOT,
            can_trigger_gate=True,
            rationale="bad policy",
        )
    for mapping in SIGNAL_MAPPING.values():
        if mapping.can_trigger_gate:
            assert mapping.check_policy is CheckPolicy.EXHAUSTIVE


def test_every_kind_maps_to_eval_metric_and_gate_input() -> None:
    assert set(SIGNAL_MAPPING) == set(SignalKind)
    inputs = to_eval_inputs(extract_signals([_conv(_user(0, "Are you sure?"))]))
    assert {i.kind for i in inputs} == set(SignalKind)
    distrust = next(i for i in inputs if i.kind is SignalKind.DISTRUST_QUERY)
    assert distrust.event_count == 1 and distrust.rate_per_conversation == 1.0
    # An incomplete mapping fails the audit instead of drifting silently.
    partial = {k: v for k, v in SIGNAL_MAPPING.items() if k is not SignalKind.REPHRASE}
    conv = _conv(_user(0, "hi"))
    audit = audit_extraction([conv], extract_signals([conv]), mapping=partial)
    assert not audit.ok and "rephrase" in audit.findings[0]


def test_missing_segment_is_flagged_not_pooled() -> None:
    conv = Conversation(
        conversation_id="c9",
        turns=(Turn(index=0, role=Role.USER, text="Are you sure?"),),
    )
    result = extract_signals([conv])
    report = segment_counts([conv], result)
    assert not report.complete
    assert set(report.incomplete_dimensions) == {"user", "release", "prompt_version", "time"}
    assert report.by_release == {"<missing>": 1}


def test_segment_breakdown_counts() -> None:
    conv = _conv(_user(0, "Are you sure?"), _user(1, "Prove it, cite your source"))
    report = segment_counts([conv], extract_signals([conv]))
    assert report.complete
    assert report.by_user == {"u1": 2}
    assert report.by_time_bucket == {"2026-12-18": 2}


def test_classifier_seam_merges_but_cannot_invent_edits() -> None:
    conv = _conv(_user(0, "hmm, that seems off somehow"))
    result = extract_signals(
        [conv],
        classifier=lambda c, t: [SignalKind.ERROR_CORRECTION, SignalKind.USER_EDIT],
    )
    assert [e.kind for e in result.events] == [SignalKind.ERROR_CORRECTION]
    assert result.preference_pairs == ()


def test_strict_parsing_rejects_bad_payloads() -> None:
    good = json.dumps([{
        "conversation_id": "c1", "user_id": "u", "release": "r", "prompt_version": "p",
        "turns": [{"index": 0, "role": "user", "text": "hi",
                   "timestamp": "2026-12-18T00:00:00Z"}],
    }])
    assert conversations_from_json(good)[0].conversation_id == "c1"
    for bad in (
        json.dumps({"not": "a list"}),
        json.dumps([{"conversation_id": "c", "turns": [{"index": 0, "role": "robot",
                                                        "text": "hi"}]}]),
        json.dumps([{"conversation_id": "c", "turns": [{"index": True, "role": "user",
                                                        "text": "hi"}]}]),
        json.dumps([{"conversation_id": "c", "turns": []},
                    {"conversation_id": "c", "turns": []}]),
        json.dumps([{"turns": []}]),
    ):
        with pytest.raises((ValueError, TypeError)):
            conversations_from_json(bad)


def test_turn_order_and_provenance_enforced() -> None:
    with pytest.raises(ValueError, match="ascending"):
        _conv(_user(1, "b"), _user(0, "a"))
    with pytest.raises(ValueError, match="provenance"):
        Conversation(conversation_id=" ", turns=())


def test_per_metric_segmentation_and_cluster_counts() -> None:
    conv = _conv(
        _user(0, "Are you sure?"),
        _user(1, "This is useless and too slow"),
        release="r9",
    )
    result = extract_signals([conv])
    report = segment_counts([conv], result)
    assert report.by_kind[SignalKind.DISTRUST_QUERY]["release"] == {"r9": 1}
    assert report.by_kind[SignalKind.COMPLAINT]["user"] == {"u1": 1}
    assert report.by_kind[SignalKind.REPHRASE]["release"] == {}
    # First matching cluster marker wins: "too slow" precedes "useless".
    assert report.complaint_clusters == {ComplaintCluster.TOO_SLOW: 1}


def test_edit_validation_no_crash_no_empty_query() -> None:
    with pytest.raises(ValueError, match="losing side"):
        _assistant(0, "  ", edited_text="real text")
    with pytest.raises(ValueError, match="no query|preceding user"):
        _conv(_assistant(0, "answer", edited_text="better answer"))
    with pytest.raises(ValueError, match="unknown turn fields"):
        conversations_from_json(json.dumps([{
            "conversation_id": "c",
            "turns": [{"index": 0, "role": "assistant", "text": "a",
                       "editedText": "b"}],
        }]))


def test_audit_catches_fabricated_pair_with_matching_count() -> None:
    from agenteval_bench.conversational_signals import PreferencePair

    conv = _conv(
        _user(0, "Summarize"),
        _assistant(1, "Revenue fell.", edited_text="Revenue rose."),
    )
    result = extract_signals([conv])
    fabricated = ExtractionResult(
        events=result.events,
        preference_pairs=(PreferencePair(
            conversation_id="c1", turn_index=1, query="Summarize",
            losing="Revenue fell.", winning="Revenue exploded.",
        ),),
        conversation_count=1,
    )
    audit = audit_extraction([conv], fabricated)
    assert not audit.ok and "not preserved" in audit.findings[0]


def test_empty_corpus_is_flagged_not_clean() -> None:
    audit = audit_extraction([], extract_signals([]))
    assert not audit.ok and "empty corpus" in audit.findings[0]


def test_polite_no_is_not_error_correction() -> None:
    kinds = _kinds(_conv(_user(0, "No, thanks, that is all")))
    assert SignalKind.ERROR_CORRECTION not in kinds
