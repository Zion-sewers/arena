"""Adversarial tests for the retrieval-unit self-containment pre-gate
(arena#97).

The acceptance core is test_m4 from the GraphRAG ch. 8-10 mechanism
battery: fully-named passes, bare "the CEO" fails, dangling pronoun
fails, cross-sentence pronoun fails under the strict rule. The rest
pins the traps: a name in a previous sentence or after the pronoun
must not rescue it, title-case-everything must not manufacture
names, declared entities must not launder bare descriptions, forged
reports must be refused at construction, and UNKNOWN must never be
admitted as if it were PASS.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from agenteval_bench.self_containment import (
    AdmissionResult,
    CorpusReport,
    RetrievalUnit,
    SelfContainmentError,
    UnitReport,
    Verdict,
    ViolationKind,
    case_from_json,
    evaluate_corpus,
    evaluate_unit,
    partition_admissible,
    render_summary,
)


def _unit(text: str, unit_id: str = "u1", declared: tuple[str, ...] = ()) -> RetrievalUnit:
    return RetrievalUnit(unit_id, text, declared)


# --- acceptance core (test_m4) -------------------------------------------


def test_m4_fully_named_unit_passes() -> None:
    report = evaluate_unit(
        _unit(
            "Satya Nadella is CEO of Microsoft. Nadella called "
            "Microsoft's acquisition of Activision Blizzard a turning "
            "point for gaming."
        )
    )
    assert report.verdict is Verdict.PASS
    assert report.violations == ()
    assert "Microsoft" in report.named_entities


def test_m4_bare_ceo_without_named_entity_fails() -> None:
    report = evaluate_unit(
        _unit("The CEO called the acquisition a turning point for the business.")
    )
    assert report.verdict is Verdict.FAIL
    surfaces = {v.surface for v in report.violations}
    assert "The CEO" in surfaces
    assert "the acquisition" in surfaces
    assert all(
        v.kind is ViolationKind.BARE_DEFINITE_DESCRIPTION
        for v in report.violations
    )


def test_m4_dangling_pronoun_fails() -> None:
    report = evaluate_unit(_unit("It was a turning point for the business."))
    assert report.verdict is Verdict.FAIL
    kinds = {v.kind for v in report.violations}
    assert ViolationKind.DANGLING_PRONOUN in kinds


def test_m4_cross_sentence_pronoun_fails_strict_rule() -> None:
    report = evaluate_unit(
        _unit(
            "Microsoft reported record revenue. It also announced "
            "layoffs, which they said were unrelated."
        )
    )
    assert report.verdict is Verdict.FAIL
    dangling = [
        v for v in report.violations if v.kind is ViolationKind.DANGLING_PRONOUN
    ]
    assert {v.surface for v in dangling} == {"It", "they"}
    assert all(v.sentence_index == 1 for v in dangling)


# --- antecedent placement -------------------------------------------------


def test_pronoun_after_named_antecedent_in_sentence_passes() -> None:
    report = evaluate_unit(
        _unit("Microsoft announced layoffs and it cited weak demand.")
    )
    # Sentence-initial Microsoft is corroborated by nothing here, so
    # this pins the corroboration rule instead: declare or restate.
    assert report.verdict is Verdict.FAIL
    declared = evaluate_unit(
        _unit(
            "Microsoft announced layoffs and it cited weak demand.",
            declared=("Microsoft",),
        )
    )
    assert declared.verdict is Verdict.PASS


def test_pronoun_before_antecedent_fails() -> None:
    report = evaluate_unit(
        _unit("It was announced by Microsoft on Tuesday.")
    )
    assert report.verdict is Verdict.FAIL


def test_restated_name_in_pronoun_sentence_passes() -> None:
    report = evaluate_unit(
        _unit(
            "Microsoft reported record revenue. Microsoft also "
            "announced layoffs, and Microsoft said the layoffs were "
            "unrelated to revenue."
        )
    )
    assert report.verdict is Verdict.PASS


def test_bare_description_with_named_entity_in_sentence_passes() -> None:
    report = evaluate_unit(
        _unit("The acquisition of Activision Blizzard by Microsoft closed.")
    )
    assert report.verdict is Verdict.PASS


def test_bare_description_named_only_in_other_sentence_fails() -> None:
    report = evaluate_unit(
        _unit("Microsoft closed a large deal. The CEO celebrated.")
    )
    assert report.verdict is Verdict.FAIL
    assert any(v.surface == "The CEO" for v in report.violations)


def test_bare_description_with_modifiers_fails() -> None:
    report = evaluate_unit(_unit("The large software company grew quickly."))
    assert report.verdict is Verdict.FAIL
    assert report.violations[0].surface == "The large software company"


def test_determiner_does_not_glue_across_clause() -> None:
    report = evaluate_unit(
        _unit("The report said revenue grew during the quarter.")
    )
    assert report.verdict is Verdict.PASS


def test_first_and_second_person_need_named_speaker() -> None:
    assert evaluate_unit(_unit("We are pleased with the results.")).verdict is Verdict.FAIL
    assert (
        evaluate_unit(
            _unit("Nadella said Microsoft was pleased, and he thanked staff.")
        ).verdict
        is Verdict.PASS
    )


def test_abbreviation_and_decimal_do_not_split_sentence() -> None:
    report = evaluate_unit(
        _unit("Dr. Smith said Acme grew 3.5 percent and it hired staff.")
    )
    assert report.sentence_count == 1
    assert report.verdict is Verdict.PASS


# --- name detection traps ---------------------------------------------------


def test_title_case_everything_manufactures_no_names() -> None:
    report = evaluate_unit(
        _unit("The CEO Called The Acquisition A Turning Point Today.")
    )
    assert report.capitalization_informative is False
    assert report.verdict is Verdict.FAIL


def test_all_caps_acronym_is_not_a_name_unless_declared() -> None:
    text = "NASA launched the probe and it reached orbit."
    assert evaluate_unit(_unit(text)).verdict is Verdict.FAIL
    assert (
        evaluate_unit(_unit(text, declared=("NASA",))).verdict is Verdict.PASS
    )


def test_declared_entity_cannot_launder_bare_description() -> None:
    with pytest.raises(SelfContainmentError, match="bare"):
        _unit("The company grew.", declared=("the company",))
    with pytest.raises(SelfContainmentError, match="bare"):
        _unit("It grew.", declared=("it",))


def test_declared_entity_must_match_as_token_sequence() -> None:
    # "Micro" declared must not match inside "Microsoft".
    report = evaluate_unit(
        _unit("Microsoft grew and it hired.", declared=("Micro",))
    )
    assert report.verdict is Verdict.FAIL


def test_mixed_case_name_counts() -> None:
    report = evaluate_unit(
        _unit("McDonald said the restaurant chain grew and it hired staff.")
    )
    assert report.verdict is Verdict.PASS


def test_sentence_initial_common_noun_is_not_a_name() -> None:
    report = evaluate_unit(_unit("Revenue grew sharply and it beat forecasts."))
    assert report.verdict is Verdict.FAIL


# --- verdict states ---------------------------------------------------------


def test_empty_unit_fails() -> None:
    report = evaluate_unit(_unit("   \n  "))
    assert report.verdict is Verdict.FAIL
    assert report.violations[0].kind is ViolationKind.EMPTY_UNIT


def test_numbers_only_unit_is_unknown() -> None:
    report = evaluate_unit(_unit("2024 3.5 17"))
    assert report.verdict is Verdict.UNKNOWN
    assert report.assessed is False


def test_non_latin_unit_is_unknown_not_pass() -> None:
    report = evaluate_unit(_unit("החברה הודיעה על רכישה חדשה אתמול."))
    assert report.verdict is Verdict.UNKNOWN


def test_corpus_verdict_aggregation() -> None:
    good = _unit("Microsoft grew in 2024 and Microsoft hired staff.", "good")
    bad = _unit("It grew.", "bad")
    unknown = _unit("2024", "unknown")
    assert evaluate_corpus((good,)).verdict is Verdict.PASS
    assert evaluate_corpus((good, unknown)).verdict is Verdict.UNKNOWN
    assert evaluate_corpus((good, bad, unknown)).verdict is Verdict.FAIL
    assert evaluate_corpus(()).verdict is Verdict.UNKNOWN
    assert evaluate_corpus(()).pass_rate is None


def test_admission_admits_only_pass() -> None:
    good = _unit("Microsoft grew in 2024 and Microsoft hired staff.", "good")
    bad = _unit("It grew.", "bad")
    unknown = _unit("2024", "unknown")
    result = partition_admissible((good, bad, unknown))
    assert [u.unit_id for u in result.admitted] == ["good"]
    assert result.rejected_ids == ("bad", "unknown")


# --- forgery and boundary types ---------------------------------------------


def test_forged_pass_report_is_refused() -> None:
    bad = _unit("It grew.")
    with pytest.raises(SelfContainmentError, match="does not match"):
        UnitReport(
            unit=bad,
            verdict=Verdict.PASS,
            violations=(),
            sentence_count=1,
            named_entities=(),
            assessed=True,
            capitalization_informative=True,
        )


def test_replace_forgery_is_refused() -> None:
    report = evaluate_unit(_unit("It grew."))
    with pytest.raises(SelfContainmentError, match="does not match"):
        dataclasses.replace(report, verdict=Verdict.PASS, violations=())


def test_forged_corpus_counts_are_refused() -> None:
    report = evaluate_unit(_unit("It grew."))
    with pytest.raises(SelfContainmentError, match="counts"):
        CorpusReport(
            reports=(report,),
            verdict=Verdict.PASS,
            pass_count=1,
            fail_count=0,
            unknown_count=0,
        )


def test_forged_admission_is_refused() -> None:
    bad = _unit("It grew.")
    report = evaluate_unit(bad)
    with pytest.raises(SelfContainmentError, match="admitted"):
        AdmissionResult(admitted=(bad,), reports=(report,))


class _LyingStr(str):
    def __eq__(self, other: object) -> bool:
        return True

    __hash__ = str.__hash__  # type: ignore[assignment]


def test_str_subclass_is_refused_at_boundary() -> None:
    with pytest.raises(SelfContainmentError, match="must be a str"):
        RetrievalUnit(_LyingStr("u1"), "Microsoft grew.")  # type: ignore[arg-type]
    with pytest.raises(SelfContainmentError, match="must be a str"):
        RetrievalUnit("u1", _LyingStr("Microsoft grew."))  # type: ignore[arg-type]


def test_bool_and_list_boundaries_are_refused() -> None:
    with pytest.raises(SelfContainmentError, match="tuple"):
        RetrievalUnit("u1", "Microsoft grew.", ["Microsoft"])  # type: ignore[arg-type]
    with pytest.raises(SelfContainmentError, match="tuple"):
        evaluate_corpus([_unit("Microsoft grew.")])  # type: ignore[arg-type]


def test_bounds_are_enforced() -> None:
    with pytest.raises(SelfContainmentError, match="exceeds"):
        _unit("word " * 5000)
    with pytest.raises(SelfContainmentError, match="control"):
        _unit("Microsoft\x00grew.")
    with pytest.raises(SelfContainmentError, match="duplicate"):
        _unit("Microsoft grew.", declared=("Microsoft", "microsoft"))


def test_duplicate_unit_ids_are_refused() -> None:
    with pytest.raises(SelfContainmentError, match="duplicate"):
        evaluate_corpus((_unit("Microsoft grew.", "x"), _unit("Acme grew.", "x")))


# --- JSON case parsing --------------------------------------------------------


def test_case_from_json_round_trip() -> None:
    payload = json.dumps(
        {
            "units": [
                {
                    "unit_id": "a",
                    "text": "NASA launched the probe and it reached orbit.",
                    "declared_entities": ["NASA"],
                }
            ]
        }
    )
    case = case_from_json(payload)
    assert evaluate_corpus(case.units).verdict is Verdict.PASS


@pytest.mark.parametrize(
    "payload",
    [
        '{"units": [{"unit_id": "a", "text": "x", "text": "y"}]}',
        '{"units": [{"unit_id": "a", "text": "x", "extra": 1}]}',
        '{"units": [{"unit_id": "a"}]}',
        '{"units": []}',
        '{"units": [{"unit_id": 7, "text": "x"}]}',
        '{"units": [{"unit_id": "a", "text": "x", "declared_entities": "NASA"}]}',
        '{"units": [{"unit_id": "a", "text": "x"}, {"unit_id": "a", "text": "y"}]}',
        "not json",
        '[{"unit_id": "a", "text": "x"}]',
    ],
)
def test_case_from_json_refuses_malformed(payload: str) -> None:
    with pytest.raises(SelfContainmentError):
        case_from_json(payload)


def test_render_summary_states_assumptions_and_violations() -> None:
    corpus = evaluate_corpus((_unit("The CEO celebrated.", "bare"),))
    rendered = render_summary(corpus)
    assert "assumptions:" in rendered
    assert "UNKNOWN units are not admitted" in rendered
    assert "bare" in rendered
    assert "The CEO" in rendered
    assert "self_containment_pass_rate: 0.0000" in rendered
    assert "self_containment_unknown_rate: 0.0000" in rendered
    empty = render_summary(evaluate_corpus(()))
    assert "self_containment_pass_rate: unmeasured (empty corpus)" in empty
    assert "self_containment_unknown_rate: unmeasured (empty corpus)" in empty


# --- critique round 1: bare-scan reachability -----------------------------


@pytest.mark.parametrize(
    "text",
    [
        # Acronym modifiers must not make the bare noun unreachable.
        "The U.S. CEO announced layoffs.",
        # Title-case text: case detection is off, and the capitalized
        # modifier must not stop the scan either.
        "The Large Company Grew Quickly Today.",
        # Three stacked modifiers evaded the old two-modifier window.
        "The very large software company grew quickly.",
        "The very large legacy enterprise software company grew.",
    ],
)
def test_bare_description_scan_reaches_past_modifiers(text: str) -> None:
    report = evaluate_unit(_unit(text))
    assert report.verdict is Verdict.FAIL
    assert any(
        v.kind is ViolationKind.BARE_DEFINITE_DESCRIPTION
        for v in report.violations
    )


def test_named_modifier_still_identifies_bare_noun() -> None:
    report = evaluate_unit(_unit("The Microsoft CEO announced layoffs."))
    assert report.verdict is Verdict.PASS


def test_clause_boundary_stops_bare_scan() -> None:
    # "company" after a reporting verb is not the head of "the
    # results"; the only bare description here is "the company" in
    # the second clause, which fails on its own.
    report = evaluate_unit(_unit("The results show company growth improved."))
    assert report.verdict is Verdict.PASS
    report = evaluate_unit(_unit("The report said the company grew."))
    assert report.verdict is Verdict.FAIL


def test_sentence_initial_demonstrative_that_fails() -> None:
    report = evaluate_unit(_unit("That was a turning point."))
    assert report.verdict is Verdict.FAIL
    assert report.violations[0].kind is ViolationKind.DANGLING_PRONOUN
    # Relative and complementizer "that" stay unflagged.
    assert (
        evaluate_unit(_unit("Microsoft reported that revenue grew.")).verdict
        is Verdict.PASS
    )
    assert (
        evaluate_unit(
            _unit("That Microsoft grew surprised analysts.")
        ).verdict
        is Verdict.PASS
    )


def test_declared_adjective_cannot_launder_bare_noun() -> None:
    with pytest.raises(SelfContainmentError):
        _unit(
            "The big company grew and it hired.",
            declared=("big company",),
        )
    # A name-like token beside the bare noun identifies it.
    _unit("The Microsoft company grew.", declared=("Microsoft company",))
    _unit("The NASA board met.", declared=("NASA board",))


# --- critique round 2: demonstratives, numerals, inflections --------------


@pytest.mark.parametrize(
    "text",
    [
        "That changed everything.",
        "That will change everything.",
        "That company grew.",
        "This company grew.",
        "The 2024 CEO announced layoffs.",
        "The 2024 acquisition closed.",
        "The CEOs announced layoffs.",
        "The boards met in private.",
        "They'll announce layoffs.",
        "It'll be a turning point.",
        "We're announcing layoffs.",
    ],
)
def test_demonstrative_numeric_and_inflected_forms_fail(text: str) -> None:
    report = evaluate_unit(_unit(text))
    assert report.verdict is Verdict.FAIL
    assert report.violations


def test_admission_result_refuses_duplicate_unit_ids() -> None:
    from agenteval_bench.self_containment import AdmissionResult

    report = evaluate_unit(_unit("Microsoft reported record revenue."))
    assert report.verdict is Verdict.PASS
    with pytest.raises(SelfContainmentError):
        AdmissionResult(
            admitted=(report.unit, report.unit),
            reports=(report, report),
        )
