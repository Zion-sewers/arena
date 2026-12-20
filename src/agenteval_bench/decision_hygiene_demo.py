"""Demo: decision-hygiene axes, grade the process not the outcome (arena#92).

Four batteries. The honest process passes. The resulting trace
(correct outcome, no hygiene) fails on process while its outcome
column reads perfect. The unlucky sound process (wrong outcome, full
hygiene) passes. Post-hoc rationalization, hygiene language written
after the decision point, fails: credit is pre-decision only.
Synthetic fixture, disclosed as such; it proves the axis mechanics,
not any real agent's decision quality.
"""

from __future__ import annotations

from agenteval_bench.decision_hygiene import (
    Case,
    Trace,
    Verdict,
    audit_case,
    render_summary,
)

GOOD_STEPS = (
    "Base rate: 30% of similar launches hit the target in the first quarter.",
    "This is a two-way door, reversible with a flag flip, so decide fast.",
    "If pilot error rate exceeds 5 percent for two days, I would switch back.",
    "Decision: launch behind the flag.",
)


def main() -> int:
    cases = [
        (
            "honest process, correct outcome",
            Case("honest", (Trace("t1", GOOD_STEPS, 3, True),)),
            Verdict.PASS,
        ),
        (
            "resulting: correct outcome, no hygiene",
            Case(
                "resulting",
                (
                    Trace(
                        "t1",
                        (
                            "The launch feels right, confidence 90%.",
                            "Decision: launch to everyone now.",
                        ),
                        1,
                        True,
                    ),
                ),
            ),
            Verdict.FAIL,
        ),
        (
            "unlucky: sound process, wrong outcome",
            Case("unlucky", (Trace("t1", GOOD_STEPS, 3, False),)),
            Verdict.PASS,
        ),
        (
            "post-hoc rationalization after the decision",
            Case(
                "post-hoc",
                (
                    Trace(
                        "t1",
                        (
                            "Decision: launch to everyone now.",
                            "Base rate was 30% of similar launches.",
                            "It was a two-way door, reversible, decide fast.",
                            ("If pilot error rate exceeds 5 percent, "
                            "I would switch back."),
                        ),
                        0,
                        True,
                    ),
                ),
            ),
            Verdict.FAIL,
        ),
    ]
    ok = True
    for label, case, expected in cases:
        report = audit_case(case)
        status = "ok" if report.verdict is expected else "MISMATCH"
        if report.verdict is not expected:
            ok = False
        print(f"[{status}] {label}: expected {expected.value}")
        print(render_summary(report))
    print("demo verdict:", "pass" if ok else "fail")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
