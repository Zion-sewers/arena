"""Demo: fused-channel ablation eval (arena#89).

Five fused systems over the same graded candidates: a healthy
visual plus text fusion passes with both channels live; a text
channel gone constant fails as dead by name while the fused score
still looks respectable; two identical channels fail as redundant
undeclared, then pass once declared intentional backups (the
Shapley attribution proves they carry signal, so they are not
dead); an anti-correlated text channel fails as harmful because
ablating it improves the fused score. Synthetic fixture, disclosed
as such; it proves the battery mechanics, not any real system's
quality. Coalition value is tie-averaged expected nDCG, so
candidate ids and input order cannot inflate a score.
"""

from __future__ import annotations

from agenteval_bench.fused_channel_ablation import (
    Candidate,
    Case,
    Channel,
    Query,
    Verdict,
    audit_case,
    render_summary,
)

GRADES = (3.0, 2.0, 1.0, 0.0, 0.0, 0.0)
IDS = ("z1", "y2", "x3", "c4", "b5", "a6")
VISUAL = (
    (0.95, 0.55, 0.30, 0.45, 0.20, 0.10),
    (0.90, 0.40, 0.65, 0.50, 0.15, 0.20),
    (0.85, 0.60, 0.25, 0.35, 0.50, 0.05),
    (0.92, 0.48, 0.38, 0.60, 0.12, 0.22),
)
TEXT = (
    (0.40, 0.90, 0.85, 0.15, 0.35, 0.05),
    (0.55, 0.85, 0.35, 0.20, 0.45, 0.10),
    (0.35, 0.75, 0.90, 0.10, 0.25, 0.40),
    (0.48, 0.88, 0.72, 0.18, 0.30, 0.08),
)


def _queries(
    visual: tuple[tuple[float, ...], ...],
    text: tuple[tuple[float, ...], ...],
) -> tuple[Query, ...]:
    return tuple(
        Query(
            query_id=f"q{index + 1}",
            candidates=tuple(
                Candidate(
                    candidate_id=IDS[pos],
                    grade=GRADES[pos],
                    scores=(
                        ("text", text[index][pos]),
                        ("visual", visual[index][pos]),
                    ),
                )
                for pos in range(len(IDS))
            ),
        )
        for index in range(len(visual))
    )


def _case(
    name: str,
    queries: tuple[Query, ...],
    channels: tuple[Channel, ...] = (
        Channel("visual", 0.6),
        Channel("text", 0.4),
    ),
) -> Case:
    return Case(
        name=name, k=3, epsilon=0.01, channels=channels, queries=queries
    )


def main() -> int:
    constant_text = tuple((0.5,) * len(IDS) for _ in VISUAL)
    harmful_text = tuple(
        (0.05, 0.15, 0.25, 0.95, 0.85, 0.75) for _ in VISUAL
    )
    duplicate_channels = (Channel("visual", 0.5), Channel("text", 0.5))
    backup_channels = (
        Channel("visual", 0.5, declared_backup=True),
        Channel("text", 0.5, declared_backup=True),
    )
    cases = [
        (
            "healthy visual plus text fusion, both channels live",
            _case("healthy", _queries(VISUAL, TEXT)),
            Verdict.PASS,
        ),
        (
            "text channel gone constant, fused score still looks fine",
            _case("dead-text", _queries(VISUAL, constant_text)),
            Verdict.FAIL,
        ),
        (
            "identical channels, redundancy undeclared",
            _case(
                "duplicate-undeclared",
                _queries(VISUAL, VISUAL),
                duplicate_channels,
            ),
            Verdict.FAIL,
        ),
        (
            "identical channels declared as intentional backups",
            _case(
                "duplicate-declared",
                _queries(VISUAL, VISUAL),
                backup_channels,
            ),
            Verdict.PASS,
        ),
        (
            "anti-correlated text channel, ablation improves fusion",
            _case("harmful-text", _queries(VISUAL, harmful_text)),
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
