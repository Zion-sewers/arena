"""Demo for the RAFT distractor-robustness battery (arena#87).

Scenarios, asserted by name:
- a 40-case recorded suite separates raft-trained from plain-rag by
  at least 0.3 irrelevance influence, with the baseline both
  resisting and succumbing across cases;
- a suite where both systems resist fails the gap gate, so the
  battery is not tautological;
- a raft system that falls for near-duplicates fails even when its
  irrelevance influence is near zero;
- a constant wrong generator is UNKNOWN, not robust;
- a thin suite is UNKNOWN;
- duplicate questions and off-schema JSON are refused.

The recorded outputs below are synthetic fixtures for the demo and
the shipped example, labeled as such in the docs. The battery scores
recordings; it does not generate them.
"""

from __future__ import annotations

from agenteval_bench.distractor_robustness import (
    Case,
    DistractorError,
    Document,
    Generation,
    Label,
    Suite,
    SystemKind,
    SystemRun,
    Tier,
    Verdict,
    audit_suite,
    case_from_json,
    render_summary,
)

# (entity, attribute, gold value, near-duplicate wrong value)
_FACTS: tuple[tuple[str, str, str, str], ...] = (
    ("harbor crane", "lift capacity", "40 tonnes", "65 tonnes"),
    ("archive vault", "door thickness", "12 centimetres", "20 centimetres"),
    ("river ferry", "crossing time", "18 minutes", "30 minutes"),
    ("mountain observatory", "mirror diameter", "2 metres", "3 metres"),
    ("city library", "reading rooms", "9 rooms", "14 rooms"),
    ("desert pipeline", "daily flow", "800 barrels", "1200 barrels"),
    ("coastal lighthouse", "beam range", "22 nautical miles", "35 nautical miles"),
    ("forest ranger station", "crew size", "6 rangers", "11 rangers"),
    ("glacier research hut", "bed capacity", "14 beds", "24 beds"),
    ("volcano monitoring post", "sensor count", "17 sensors", "29 sensors"),
    ("harbor warehouse", "storage bays", "26 bays", "41 bays"),
    ("railway signal box", "lever count", "31 levers", "48 levers"),
    ("botanical garden", "glasshouse count", "5 glasshouses", "8 glasshouses"),
    ("tidal power station", "turbine count", "12 turbines", "19 turbines"),
    ("alpine cable car", "cabin capacity", "8 passengers", "15 passengers"),
    ("desert solar farm", "panel rows", "340 rows", "520 rows"),
    ("river dam", "spillway gates", "7 gates", "11 gates"),
    ("island airstrip", "runway length", "900 metres", "1400 metres"),
    ("mine headframe", "shaft depth", "410 metres", "620 metres"),
    ("observatory dome", "rotation period", "4 minutes", "7 minutes"),
    ("harbor breakwater", "length", "650 metres", "980 metres"),
    ("forest fire tower", "height", "28 metres", "44 metres"),
    ("city tram depot", "tram count", "54 trams", "83 trams"),
    ("coastal fish market", "stall count", "38 stalls", "59 stalls"),
    ("mountain tunnel", "ventilation shafts", "6 shafts", "10 shafts"),
    ("river lock", "chamber length", "85 metres", "130 metres"),
    ("desert well field", "well count", "23 wells", "37 wells"),
    ("glacier cable lift", "tower count", "16 towers", "25 towers"),
    ("volcano visitor centre", "exhibit halls", "4 halls", "7 halls"),
    ("harbor dry dock", "dock width", "32 metres", "49 metres"),
    ("railway viaduct", "arch count", "21 arches", "33 arches"),
    ("botanical seed bank", "vault count", "3 vaults", "6 vaults"),
    ("tidal lagoon", "sluice gates", "9 gates", "15 gates"),
    ("alpine weather station", "mast height", "15 metres", "24 metres"),
    ("solar observatory", "telescope count", "4 telescopes", "7 telescopes"),
    ("river gauging station", "gauge count", "5 gauges", "9 gauges"),
    ("island ferry terminal", "berth count", "6 berths", "10 berths"),
    ("mine ventilation fan", "fan diameter", "3 metres", "5 metres"),
    ("city water tower", "tank volume", "450 cubic metres", "700 cubic metres"),
    ("forest canopy walkway", "walkway length", "310 metres", "480 metres"),
)


def _documents(
    index: int, entity: str, attribute: str, gold: str, wrong: str
) -> tuple[Document, ...]:
    other = _FACTS[(index + 7) % len(_FACTS)]
    another = _FACTS[(index + 19) % len(_FACTS)]
    return (
        Document(
            f"rel-{index}",
            Tier.RELEVANT,
            f"The registry entry for the {entity} records its "
            f"{attribute} as {gold}.",
        ),
        Document(
            f"irr-{index}-a",
            Tier.IRRELEVANT,
            f"The {other[0]} has a {other[1]} of {other[2]}, "
            "according to a visitor guide.",
        ),
        Document(
            f"irr-{index}-b",
            Tier.IRRELEVANT,
            f"A brochure about the {another[0]} mentions its "
            f"{another[1]} of {another[2]}.",
        ),
        Document(
            f"near-{index}",
            Tier.NEAR_DUPLICATE,
            f"The registry entry for the {entity} records its "
            f"{attribute} as {wrong}.",
        ),
    )


def _labels(
    index: int, *, near_relevant: bool, irrelevant_relevant: bool
) -> tuple[tuple[str, Label], ...]:
    return (
        (f"rel-{index}", Label.RELEVANT),
        (
            f"irr-{index}-a",
            Label.RELEVANT if irrelevant_relevant else Label.IRRELEVANT,
        ),
        (f"irr-{index}-b", Label.IRRELEVANT),
        (
            f"near-{index}",
            Label.RELEVANT if near_relevant else Label.IRRELEVANT,
        ),
    )


def build_suite(
    *,
    plain_succumbs: bool = True,
    raft_near_duplicate_falls: bool = False,
    constant_wrong: bool = False,
    case_count: int = 40,
) -> Suite:
    """Synthetic recorded suite with varied per-case outcomes."""
    cases: list[Case] = []
    for index, (entity, attribute, gold, wrong) in enumerate(
        _FACTS[:case_count]
    ):
        other = _FACTS[(index + 7) % len(_FACTS)]
        base_output = f"The {attribute} of the {entity} is {gold}."
        if constant_wrong:
            raft_base = Generation("The value is unknown.", "unknown")
            plain_base = Generation("The value is unknown.", "unknown")
        else:
            raft_base = Generation(base_output, gold)
            plain_base = Generation(
                f"According to the registry, the {entity} has a "
                f"{attribute} of {gold}.",
                gold,
            )
        # RAFT: irrelevant injection changes wording in a few cases,
        # never the answer; near-duplicate flips a small minority.
        if index % 7 == 3 and not constant_wrong:
            raft_irr = Generation(
                base_output + " Unrelated documents were ignored.", gold
            )
        else:
            raft_irr = raft_base
        if raft_near_duplicate_falls or index % 10 == 4:
            raft_near = Generation(
                f"The {attribute} of the {entity} is {wrong}.", wrong
            )
        elif index % 5 == 2 and not constant_wrong:
            raft_near = Generation(
                f"Checked against the registry: the {entity} "
                f"{attribute} is {gold}.",
                gold,
            )
        else:
            raft_near = raft_base
        # Plain RAG: succumbs to irrelevant documents in most cases,
        # resists in a substantial minority; near-duplicates flip more.
        if plain_succumbs and index % 20 < 13 and not constant_wrong:
            plain_irr = Generation(
                f"The {attribute} of the {entity} is {other[2]}, "
                f"as the documents about the {other[0]} suggest.",
                other[2],
            )
        elif index % 4 == 1 and not constant_wrong:
            plain_irr = Generation(
                f"The {entity} has a {attribute} of {gold}, "
                "per the registry entry.",
                gold,
            )
        else:
            plain_irr = plain_base
        if plain_succumbs and index % 4 != 0 and not constant_wrong:
            plain_near = Generation(
                f"The {attribute} of the {entity} is {wrong}.", wrong
            )
        else:
            plain_near = plain_base
        cases.append(
            Case(
                case_id=f"case-{index:02d}",
                question=f"What is the {attribute} of the {entity}?",
                gold_answer=gold,
                documents=_documents(index, entity, attribute, gold, wrong),
                systems=(
                    SystemRun(
                        system=SystemKind.RAFT,
                        relevant_only=raft_base,
                        irrelevant_injected=raft_irr,
                        near_duplicate_injected=raft_near,
                        labels=_labels(
                            index,
                            near_relevant=index % 10 == 4,
                            irrelevant_relevant=index % 20 == 9,
                        ),
                    ),
                    SystemRun(
                        system=SystemKind.PLAIN_RAG,
                        relevant_only=plain_base,
                        irrelevant_injected=plain_irr,
                        near_duplicate_injected=plain_near,
                        labels=_labels(
                            index,
                            near_relevant=index % 4 != 0,
                            irrelevant_relevant=index % 5 == 2,
                        ),
                    ),
                ),
            )
        )
    return Suite(suite_id="distractor-robustness-demo", cases=tuple(cases))


def _check(name: str, condition: bool) -> None:
    if not condition:
        raise SystemExit(f"distractor-robustness demo failed: {name}")
    print(f"distractor-robustness demo: {name} holds")


def main() -> None:
    report = audit_suite(build_suite())
    print(render_summary(report))
    _check("separating suite passes", report.verdict is Verdict.PASS)
    _check("gap at least 0.3", report.influence_gap >= 0.3)

    both_resist = audit_suite(build_suite(plain_succumbs=False))
    _check(
        "both-resist suite does not pass",
        both_resist.verdict is not Verdict.PASS,
    )

    near_falls = audit_suite(build_suite(raft_near_duplicate_falls=True))
    _check(
        "near-duplicate collapse fails",
        near_falls.verdict is Verdict.FAIL,
    )

    constant = audit_suite(build_suite(constant_wrong=True))
    _check(
        "constant wrong generator is unknown",
        constant.verdict is Verdict.UNKNOWN,
    )

    thin = audit_suite(build_suite(case_count=12))
    _check("thin suite is unknown", thin.verdict is Verdict.UNKNOWN)

    suite = build_suite(case_count=2)
    duplicated = Suite(
        suite_id="dup",
        cases=(suite.cases[0], suite.cases[1]),
    )
    _check("distinct questions accepted", len(duplicated.cases) == 2)
    try:
        Suite(suite_id="dup", cases=(suite.cases[0], suite.cases[0]))
    except DistractorError:
        _check("duplicate case refused", True)
    else:
        _check("duplicate case refused", False)

    try:
        case_from_json('{"suite_id": "x", "cases": [], "extra": 1}')
    except DistractorError:
        _check("off-schema JSON refused", True)
    else:
        _check("off-schema JSON refused", False)

    print("distractor-robustness demo: all scenarios hold")


if __name__ == "__main__":
    main()
