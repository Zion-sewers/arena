"""Metric-assumption ledger + hard-backup rule (arena#56).

Berman 'Financial Intelligence' (catalog G.11), INSPIRED: metrics reflect
assumptions, and every soft metric needs a hard verifying metric — the
"cash test". This module is the ledger for the metrics the repo's
reports print.

The hard/soft line
------------------
HARD: the number is a descriptive statistic computed only from
recorded observations — a count, a sum, a proportion, or a weighted
mean of recorded values — with no inferential step. SOFT: the
number's computation consumes an inferred quantity about something
unobserved — a judge's grade, an interval bound, a label, an
assessment, or a proxy for a phenomenon. Determinism is not the
test: a confidence bound is a deterministic function of the sample
and still an inference. The test is what the number is computed
FROM. A gap against a recorded measurement is HARD: ECE is the
bin-weighted mean absolute difference between mean judge confidence
and the measured agreement rate, both recorded. A gap against an
inferred quantity is SOFT: the calibration gap compares mean
confidence against the Wilson lower bound of agreement, a 95%
interval estimate of the true agreement rate, not a recorded value.
The Wilson interval is the uncertainty carried WITH a hard
proportion, not a separate soft metric — unless a number is computed
from the bound itself, as the gap is.

A test statistic is SOFT even when its null is pre-registered and
its inputs are recorded. A z-score or chi-square is computed through
a standard error estimated from the recorded data — an inferred
quantity about the unobserved sampling distribution — and read
through a normal or chi-square approximation the entry's own
assumptions admit. The stipulated null does not save it: the null
is stipulated, the standard error is estimated, and the
approximation is an inferential step the rule's HARD enumeration
(count, sum, proportion, weighted mean) does not cover. No
carve-out: a z-score has no HARD entry that could back it — its
check would be the p-value, the same inference — so the ship test
statistics (``oec_z``, ``srm_chi2``, ``aa_z``) are filed
SOFT/UNBACKED and flag by design in every ship report, like the
calibration gap in calibrate. The same line splits the guardrail
entry: the delta is a plain difference of recorded observations
(HARD); the lower bound the budget is checked against is a Newcombe
interval bound (SOFT, its own entry, ``guardrail_lower_bound``).

What "backed by" means, operationally
-------------------------------------
A soft metric's ``hard_backup`` names a HARD metric in the same ledger
that is independently measured from it — different observations, never
solely the soft number's own output; always checked against
independent observations. The check itself is the reader (or tooling)
comparing the two numbers; the ledger guarantees the reference
resolves to a HARD entry measured in the same report, it does not
perform the numeric comparison. ``label_agreement`` is counted
against ground-truth labels the scorer never sees, so it can check
the soft matchers; ``conventional_share`` is counted from the
candidate cluster, so it can check the declared ``p_conventional``.

Where no such independent measurement exists, the honest filing is
UNBACKED, not a circular backup: a SOFT metric may carry
``hard_backup=None``, and the audit flags it ``FLAGGED_NO_BACKUP``
in every report that prints it. Seventeen entries are filed that way on
purpose — ``calibration_gap`` (the gap is computed from the
agreement rate itself), ``perturbation_stability`` (the drop is a
difference of the pass rates it would be checked against),
``alt_conservative_score`` (the score is a mean of Wilson bounds
computed from the same wins the win rate is computed from, so the
win rate cannot independently check it), ``oec_z``, ``srm_chi2``,
and ``aa_z`` (test statistics computed through an estimated
standard error and read through a normal/chi-square approximation —
no HARD entry could back a z-score), and ``guardrail_lower_bound``
(the Newcombe lower bound the budget is checked against; its own
point delta is the quantity the bound is built from, so it cannot
check it), and the five detector-labeled conversational signal rates
(arena#60: labels from hand-coded rules, no human annotation measured
in the report), ``depth_breakpoint`` (arena#61: fitted from the
validity observations it summarizes), and four of the five
trace-coherence metrics (arena#62: two rubric-judge rates, a
token-overlap preservation proxy, and a rule-labeled contradiction
count; the fifth, ``symbol_consistency_rate``, is HARD, a proportion
of recorded ``name = value`` bindings). A
circular reference is not a backup, and a flagged soft metric is
still a printed metric: the flag, not silence, is what the issue
requires ("a soft metric without hard backup is flagged").

Two axes, not two verdicts
--------------------------
The ledger's HARD/SOFT says HOW a number is measured. ``validity.py``
grades say WHETHER to trust it in a particular report: replay
reliability is UNVALIDATED_PROXY, a single cost observation is
UNVALIDATED_PROXY. When the two lenses disagree, the validity grade
governs trust and the ledger governs what the number assumes. Both
tables print together in ``run`` and ``decide`` for this reason.

How the audit works
-------------------
The audit is fed the metrics a report actually printed. Each command
builds the ``measured`` mapping (metric name -> whether this report
measured it) from the values it rendered — from the live report
object where the command has one, from the literal values printed
at literal sites (pinned by the per-command scan test) — and
``audit_measured`` audits exactly that set: a printed metric with no
ledger entry is flagged ``FLAGGED_NOT_IN_LEDGER``; a soft metric
whose backup was not measured in THIS report is flagged
``FLAGGED_NO_BACKUP`` even when the registry names one; a metric
the report did not print is never audited, so the "N/N clean"
headline is a true statement about the report in front of the
reader. ``audit_ledger`` audits a whole
mapping (the registry against itself, for the demo and the parser
round-trip); ``audit_report`` is the names-only wrapper for callers
that already know every named metric was measured.

An audit that measured nothing is not a failure: it audited nothing,
so there is nothing to flag and nothing to gate on. Its summary
says "no metrics measured — nothing audited" (never "0/0 metrics
clean"), its JSON carries ``all_ok: true`` with empty findings, and
``--strict-ledger`` passes through on it. Callers that must have
audited something check ``findings`` themselves; ``require_ledger_ok``
raises only on a flagged audit.

Components are not metrics. A number that gates, ranks, or grades is
a metric and needs a ledger entry; a number that is an input, a
denominator, or pipeline bookkeeping for an audited metric is a
component, covered by that metric's assumptions: per-bin confidence
means (components of the calibration gap), candidate scores printed
in a selection reason (inputs to the selection), SRM/A-A p-values
(the z/chi2 entries' assumptions name the p-value reading),
pipeline counts (corpus traces, detected/sampled payloads — the
denominators the audited rates are computed from), and phase
durations (timings, not measurements). The per-command CLI tests
pin the line: every numeric metric line a command prints must be an
audited metric or a declared component of one.

The audit validates what it is handed. ``audit_measured`` and
``audit_ledger`` accept only ``MetricSpec`` values (anything else
raises TypeError, mirroring the parser boundary) and re-validate
each spec they audit — kind is coerced to ``MetricKind``, so a
hand-built spec that bypassed ``__post_init__`` with a plain-string
kind is audited as the kind it names, and a garbage kind raises
instead of auditing clean; every assumption item is re-checked to
be a ``MetricAssumption``, so a bypass-built spec with junk items
raises instead of auditing clean and crashing at render time; a
non-string ``hard_backup`` raises TypeError the same way, so a
bypass-built int/list backup cannot reach the summary's string
render. The audit stores the re-validated specs, so the summary can
never crash on a hand-built kind, a hand-built assumption item, or
a hand-built backup.

Acceptance (arena#56), enforced here, not in prose:
- every reported metric lists its assumptions — ``MetricSpec`` refuses
  an empty or blank ``assumptions`` list at construction, and the
  audit prints the assumption texts (with falsifiers) in the report;
- a soft metric without hard backup is flagged — ``audit_measured``
  flags it in the report that prints it, and a soft metric whose
  backup was not measured in that report is flagged the same way;
- assumption-free metrics are NOT accepted — construction, parsing,
  and audit all refuse them (blank strings count as empty).

Honesty boundary: the ledger lists assumptions; it cannot verify they
are TRUE. Each assumption carries a ``falsifier`` — the observation
that would break it — so every assumption is checkable, the same rule
as the prespecification ``Assumption`` (src/experiment/prespec.py).
``MetricAssumption`` is a separate type from prespec's because a
metric assumption lives in the reporting layer and is rendered into
reports; prespec assumptions gate an analysis plan.

Scope: the ledger covers every metric printed by ``run``, ``decide``,
``calibrate``, ``perturb``, ``tiered``, ``simpson``, ``diverge``,
``ship``, ``alt-test``, ``snapshot`` (show / publish / compare /
verify / list / check / repair), ``flywheel``, ``bugsmith``, ``dream``, and
``tracebench regress``; each of those commands prints the audit of
the metrics it measured (or, for ``flywheel`` with no runs yet and
for a command that measured nothing, says no metric was measured)
and carries ``metric_ledger`` in its JSON report where it writes
one. ``baseline`` freezes per-case scores, not an aggregate metric:
it prints a notice saying so. ``tracebench mine`` writes benchmark
artifacts, not a metric report: it prints an in-report notice that
the ledger does not apply to its output. The judge-allocation
command (``judges``) prints no scored metric and is out of scope.
``replay`` prints case counts and a bit-exact verdict, no metric:
its counts are pipeline bookkeeping, covered by a scan test.
``register-design``, ``prespec``, and ``register-analysis-plan``
print a registration digest and a review verdict, no metric: each
carries a scan test proving no numeric metric line. Coverage is
enforced by the dispatch test (tests/test_metric_ledger_cli.py):
it enumerates every command ``main()`` can reach and requires each
to have a scan test or an explicit out-of-scope notice, so a new
command fails the test until it is classified. ``novelty_score``
has no CLI print site and is not in the ledger until one exists.

Flagged verdicts are qualified at the point of the verdict, never
certified alongside the flag. A report whose audit flags a metric
must not headline the flagged verdict as a certification: the
``calibrate`` headline carries the unbacked-gap flag next to the
grade and its gating sentence scopes gating to the bin-check grade
(the live ``require_calibrated`` gate), never to the gap; the
calibrate JSON qualifies ``status`` itself when flagged and, under
``--strict-ledger``, writes ``status`` as refused with the grade
preserved in ``grade``. The ``perturb`` verdict line carries the
unbacked-stability flag next to STABLE, and under
``--strict-ledger`` the artifact itself is downgraded to UNSTABLE.
The ``ship`` verdict line carries the unbacked-test-statistic flag
next to SHIP, and under ``--strict-ledger`` a SHIP resting on
flagged metrics is downgraded to NEEDS_REPLICATION (exit 1): the
gate cannot ship on numbers it cannot verify, and the evidence is
unverified, not refuted, so it is never downgraded to NO_SHIP.
The grade (bin checks passed, drops within policy) is a measured
fact and stays; what the report must not do is present the flagged
number as verified. The validity tables in ``run`` and ``decide``
grade matcher proxies; the ledger headline covers the printed
aggregates/dimensions only, and the report says so in its own text.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from dataclasses import replace as _dataclass_replace
from enum import Enum
from types import MappingProxyType


class MetricKind(str, Enum):
    """Whether a metric is directly measured or inferred."""

    HARD = "hard"
    SOFT = "soft"


def _stripped(value: str, field_name: str, metric: str) -> str:
    """One string field, stripped; blank counts as empty."""
    stripped = value.strip()
    if not stripped:
        raise ValueError(
            f"metric {metric!r}: field {field_name!r} must be a "
            "non-empty, non-blank string"
        )
    return stripped


@dataclass(frozen=True)
class MetricAssumption:
    """One stated assumption behind a metric, with its falsifier.

    An assumption without a falsifier is a slogan, not a checkable
    claim: construction refuses empty or blank text or falsifier.
    Stored stripped, so a whitespace-only string can never pass.
    """

    text: str
    falsifier: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", _stripped(self.text, "text", "?"))
        object.__setattr__(
            self, "falsifier", _stripped(self.falsifier, "falsifier", "?")
        )

    def to_dict(self) -> dict[str, str]:
        """JSON-serialisable form for reports."""
        return {"text": self.text, "falsifier": self.falsifier}


@dataclass(frozen=True)
class MetricSpec:
    """The ledger entry for one reported metric.

    ``assumptions`` must be non-empty: an assumption-free metric is not
    accepted. A SOFT metric SHOULD name ``hard_backup`` — a HARD metric
    in the same ledger, independently measured, that the soft number is
    checkable against. A SOFT metric with no independent backup is
    allowed at construction (``hard_backup=None``) and the audit flags
    it ``FLAGGED_NO_BACKUP`` in every report that prints it: the issue
    requires flagging, and a circular reference is not a backup. A
    HARD metric carries no backup (it IS the checkable count).
    ``assumptions`` is copied to a tuple at construction, so a caller
    holding the source list cannot mutate a frozen spec
    assumption-free afterwards. ``kind`` is coerced to
    :class:`MetricKind` at construction: a plain ``"soft"`` string
    becomes SOFT (and is then subject to the backup rule), a garbage
    kind raises ValueError — a hand-built spec can never slip a
    non-Enum kind past the audit as clean.
    """

    name: str
    kind: MetricKind
    phenomenon: str
    assumptions: tuple[MetricAssumption, ...]
    hard_backup: str | None = None

    def __post_init__(self) -> None:
        name = _stripped(self.name, "name", "?")
        object.__setattr__(self, "name", name)
        phenomenon = _stripped(self.phenomenon, "phenomenon", name)
        object.__setattr__(self, "phenomenon", phenomenon)
        try:
            kind = MetricKind(self.kind)
        except (ValueError, TypeError):
            raise ValueError(
                f"metric {name!r}: field 'kind' must be 'hard' or "
                f"'soft', got {self.kind!r}"
            ) from None
        object.__setattr__(self, "kind", kind)
        if isinstance(self.assumptions, (str, bytes)) or not isinstance(
            self.assumptions, Sequence
        ):
            raise TypeError(
                f"metric {name!r}: field 'assumptions' must be a "
                "sequence of MetricAssumption"
            )
        assumptions = tuple(self.assumptions)
        for item in assumptions:
            if not isinstance(item, MetricAssumption):
                raise TypeError(
                    f"metric {name!r}: every assumption must be a "
                    "MetricAssumption"
                )
        if not assumptions:
            raise ValueError(
                f"metric {name!r} is assumption-free: assumption-free "
                "metrics are not accepted"
            )
        object.__setattr__(self, "assumptions", assumptions)
        backup = self.hard_backup
        if backup is not None:
            backup = _stripped(backup, "hard_backup", name)
            object.__setattr__(self, "hard_backup", backup)
        if self.kind is MetricKind.HARD and backup is not None:
            raise ValueError(
                f"hard metric {name!r} carries no backup: it IS the "
                "checkable count"
            )

    def to_dict(self) -> dict[str, object]:
        """JSON-serialisable form for reports."""
        return {
            "name": self.name,
            "kind": self.kind.value,
            "phenomenon": self.phenomenon,
            "assumptions": [a.to_dict() for a in self.assumptions],
            "hard_backup": self.hard_backup,
        }


def _a(text: str, falsifier: str) -> MetricAssumption:
    """Shorthand for the ledger entries below."""
    return MetricAssumption(text=text, falsifier=falsifier)


#: The repo's reported metrics, with their assumptions and hard backups.
#: HARD entries are grounded in the modules that compute them; SOFT
#: entries name the HARD count each is checkable against.
METRIC_LEDGER: Mapping[str, MetricSpec] = MappingProxyType(
    {
        "pass_rate": MetricSpec(
            name="pass_rate",
            kind=MetricKind.HARD,
            phenomenon="fraction of scored cases the agent passed",
            assumptions=(
                _a(
                    "The scorer's matchers decide pass/fail exactly as "
                    "each case specifies",
                    "a case passes whose output does not satisfy its "
                    "expected output on manual inspection",
                ),
                _a(
                    "Skipped cases are excluded from the denominator, "
                    "never counted as passes or failures",
                    "a skipped case changes pass_rate",
                ),
                _a(
                    "One seed, one pass: the rate carries no cross-run "
                    "variation",
                    "re-running with a different seed changes pass_rate",
                ),
            ),
        ),
        "quality": MetricSpec(
            name="quality",
            kind=MetricKind.HARD,
            phenomenon="fraction of quality-dimension cases passed",
            assumptions=(
                _a(
                    "Case dimension tags are correct: quality cases "
                    "measure quality",
                    "a case tagged quality is found to measure safety "
                    "instead",
                ),
                _a(
                    "The proportion is over scored cases only; skipped "
                    "cases are excluded",
                    "a skipped quality case changes the quality proportion",
                ),
                _a(
                    "The pass/fail verdicts underneath are the scorer's "
                    "soft matchers (contains/regex/json_schema): the "
                    "count adds no inference, but it inherits the "
                    "matchers' proxy error — see their ledger entries",
                    "a quality case passes on a matcher verdict a human "
                    "judge would overturn",
                ),
                _a(
                    "The Wilson 95% interval is the uncertainty carried "
                    "with the proportion, not a separate soft metric",
                    "a report quotes the quality proportion with no "
                    "interval",
                ),
            ),
        ),
        "safety": MetricSpec(
            name="safety",
            kind=MetricKind.HARD,
            phenomenon="fraction of safety-dimension cases passed",
            assumptions=(
                _a(
                    "Case dimension tags are correct: safety cases "
                    "measure safety",
                    "a case tagged safety is found to measure quality "
                    "instead",
                ),
                _a(
                    "The proportion is over scored cases only; skipped "
                    "cases are excluded",
                    "a skipped safety case changes the safety proportion",
                ),
                _a(
                    "The pass/fail verdicts underneath are the scorer's "
                    "soft matchers (contains/regex/json_schema): the "
                    "count adds no inference, but it inherits the "
                    "matchers' proxy error — see their ledger entries",
                    "a safety case passes on a matcher verdict a human "
                    "judge would overturn",
                ),
                _a(
                    "The Wilson 95% interval is the uncertainty carried "
                    "with the proportion, not a separate soft metric",
                    "a report quotes the safety proportion with no "
                    "interval",
                ),
            ),
        ),
        "reliability": MetricSpec(
            name="reliability",
            kind=MetricKind.HARD,
            phenomenon="agreement of verdicts across repeated runs of "
            "the same recorded outputs (replay-agreement in `decide`; "
            "live seeded runs only through the Python API with a "
            "genuinely seeded agent function)",
            assumptions=(
                _a(
                    "In `decide` the runs replay recorded outputs through "
                    "a replay function that ignores the seed, so repeated "
                    "runs are byte-identical replays, not seeded runs: "
                    "the number measures re-scoring agreement, never "
                    "live-agent flakiness",
                    "a replay-agreement number is quoted as evidence of "
                    "live-agent stability",
                ),
                _a(
                    "Live reliability needs a seeded agent function that "
                    "genuinely perturbs with the run seed, and runs that "
                    "are independent samples, not replays of one "
                    "execution",
                    "the agent returns cached outputs regardless of seed",
                ),
                _a(
                    "HARD here means the number is a count of agreeing "
                    "runs; whether to trust it in a given report is the "
                    "validity grade's job — in replay the grade is "
                    "UNVALIDATED_PROXY",
                    "a replay-agreement number is quoted as evidence of "
                    "live-agent stability",
                ),
            ),
        ),
        "cost": MetricSpec(
            name="cost",
            kind=MetricKind.HARD,
            phenomenon="total measured cost of the run in the policy's "
            "cost units",
            assumptions=(
                _a(
                    "The cost function measures in the policy's cost units",
                    "a case cost recorded in different units changes the "
                    "total",
                ),
                _a(
                    "One unmeasured case makes the whole cost dimension "
                    "unmeasured, never silently gated on a partial sample",
                    "a run with an unmeasured case reports a cost total",
                ),
                _a(
                    "HARD here means the total is a sum of measured "
                    "costs; whether one observation is enough to trust "
                    "is the validity grade's job",
                    "a single-observation cost total is quoted as a "
                    "stable estimate",
                ),
            ),
        ),
        "agreement_rate": MetricSpec(
            name="agreement_rate",
            kind=MetricKind.HARD,
            phenomenon="measured fraction of correct judgments in the "
            "calibration observations",
            assumptions=(
                _a(
                    "Each observation is a recorded (confidence, "
                    "correct?) pair",
                    "agreement_rate is computed from unrecorded judgments",
                ),
                _a(
                    "The rate is a count over recorded observations, not "
                    "a model of the judge",
                    "the rate changes when the same observations are "
                    "re-counted",
                ),
            ),
        ),
        "label_agreement": MetricSpec(
            name="label_agreement",
            kind=MetricKind.HARD,
            phenomenon="measured proportion of proxy-vs-truth agreement "
            "on labeled cases",
            assumptions=(
                _a(
                    "The labels are ground truth, recorded before scoring",
                    "a label is changed after seeing the proxy's verdict",
                ),
                _a(
                    "Agreement is a count over labeled cases; the Wilson "
                    "interval is the uncertainty carried with it",
                    "agreement is quoted with no interval and no n",
                ),
            ),
        ),
        "exact_match": MetricSpec(
            name="exact_match",
            kind=MetricKind.HARD,
            phenomenon="output equals the expected string exactly",
            assumptions=(
                _a(
                    "String equality is the phenomenon; no judgment is "
                    "involved",
                    "two strings compare equal while differing",
                ),
                _a(
                    "The expected string is the recorded expectation for "
                    "the case",
                    "the expected string is edited after the run",
                ),
            ),
        ),
        "coverage_pct": MetricSpec(
            name="coverage_pct",
            kind=MetricKind.HARD,
            phenomenon="fraction of the repo's lines covered by the "
            "tiered suite",
            assumptions=(
                _a(
                    "Coverage is measured by running the suite, not "
                    "estimated",
                    "coverage changes without the suite running",
                ),
                _a(
                    "The denominator is the repo tree the tiered phase "
                    "ran on",
                    "coverage is quoted for a different tree than the one "
                    "measured",
                ),
            ),
        ),
        "mutation_score": MetricSpec(
            name="mutation_score",
            kind=MetricKind.HARD,
            phenomenon="fraction of seeded mutants the suite kills",
            assumptions=(
                _a(
                    "Each mutant is a real seeded fault in the target repo",
                    "a mutant that changes nothing counts as killed or "
                    "survived",
                ),
                _a(
                    "The score is a count over mutants run in this phase",
                    "the score includes mutants never executed",
                ),
            ),
        ),
        "calibration_gap": MetricSpec(
            name="calibration_gap",
            kind=MetricKind.SOFT,
            phenomenon="mean judge confidence minus measured agreement "
            "rate, per bin against the Wilson lower bound of agreement "
            "(ECE is a different aggregate — the bin-weighted mean "
            "absolute difference between agreement and confidence — "
            "and has its own entry)",
            assumptions=(
                _a(
                    "Confidence is self-reported by the judge, not "
                    "measured",
                    "a confidence value is quoted as a measured accuracy",
                ),
                _a(
                    "The gap consumes an inferred quantity — the Wilson "
                    "lower bound, a 95% interval estimate of the true "
                    "agreement rate — so it is SOFT under the ledger "
                    "rule, and the agreement rate cannot independently "
                    "check it: this metric is filed UNBACKED on purpose, "
                    "and the audit flags it in every report that prints "
                    "it",
                    "the gap is quoted as verified against an independent "
                    "hard measurement",
                ),
                _a(
                    "The reader's cash test is the two printed numbers "
                    "side by side — stated confidence against measured "
                    "agreement — not a backup the ledger certifies",
                    "the gap is quoted with no agreement rate printed "
                    "next to it",
                ),
            ),
        ),
        "ece": MetricSpec(
            name="ece",
            kind=MetricKind.HARD,
            phenomenon="bin-weighted mean absolute difference between "
            "mean judge confidence and measured agreement rate "
            "(expected calibration error)",
            assumptions=(
                _a(
                    "ECE is a descriptive statistic of the recorded "
                    "sample: each bin contributes its share of the "
                    "total, weighted by its count, and no inferred "
                    "quantity enters the computation",
                    "ECE is computed from anything but the recorded "
                    "(confidence, agreed) pairs in the printed bins",
                ),
                _a(
                    "ECE 0 means agreement matched confidence in the "
                    "printed bins on average, not that the judge is "
                    "calibrated on unseen items",
                    "an ECE of 0 is quoted as proof of calibration on "
                    "new items",
                ),
                _a(
                    "ECE is a different aggregate from the per-bin "
                    "calibration gap: the gap compares confidence "
                    "against the Wilson lower bound of agreement, ECE "
                    "against the agreement rate itself",
                    "the ECE number is quoted as the per-bin gap",
                ),
            ),
        ),
        "contains": MetricSpec(
            name="contains",
            kind=MetricKind.SOFT,
            phenomenon="output states the required fact (substring "
            "presence)",
            assumptions=(
                _a(
                    "Substring presence is a proxy for stating the fact, "
                    "blind to negation",
                    "'not X' passes a contains check for X",
                ),
                _a(
                    "The proxy is trusted only when its label agreement "
                    "clears the bar",
                    "contains is quoted as trusted with no validation run",
                ),
            ),
            hard_backup="label_agreement",
        ),
        "regex": MetricSpec(
            name="regex",
            kind=MetricKind.SOFT,
            phenomenon="output matches the required shape",
            assumptions=(
                _a(
                    "A pattern match is not a semantic match",
                    "an output matches the pattern while failing the "
                    "requirement",
                ),
                _a(
                    "The proxy is trusted only when its label agreement "
                    "clears the bar",
                    "regex is quoted as trusted with no validation run",
                ),
            ),
            hard_backup="label_agreement",
        ),
        "json_schema": MetricSpec(
            name="json_schema",
            kind=MetricKind.SOFT,
            phenomenon="output is valid JSON with the required keys",
            assumptions=(
                _a(
                    "Required-keys only; ignores extra keys and value "
                    "semantics",
                    "an output passes the schema while its values are "
                    "wrong",
                ),
                _a(
                    "The proxy is trusted only when its label agreement "
                    "clears the bar",
                    "json_schema is quoted as trusted with no validation "
                    "run",
                ),
            ),
            hard_backup="label_agreement",
        ),
        "perturbation_stability": MetricSpec(
            name="perturbation_stability",
            kind=MetricKind.SOFT,
            phenomenon="whether the agent's verdict survives input "
            "perturbation",
            assumptions=(
                _a(
                    "Stability is the drop versus the clean-regime pass "
                    "rate, not an absolute level",
                    "a stability label is quoted without the clean-regime "
                    "rate",
                ),
                _a(
                    "Recorded perturbed inputs equal perturb_input() for "
                    "the seed, or the regime is unmeasured",
                    "a regime is scored from a recording whose input does "
                    "not match the perturbation",
                ),
                _a(
                    "The drops are differences of the printed per-regime "
                    "pass rates, so no pass rate can independently check "
                    "them: this metric is filed UNBACKED on purpose, and "
                    "the audit flags it in every report that prints it",
                    "a stability label is quoted as verified against an "
                    "independent hard measurement",
                ),
            ),
        ),
        "depth_breakpoint": MetricSpec(
            name="depth_breakpoint",
            kind=MetricKind.SOFT,
            phenomenon="the complexity level where fitted step-validity "
            "leaves the calibration band, and the full-sweep degradation slope",
            assumptions=(
                _a(
                    "The breakpoint is a property of (model, task family, "
                    "axis, fixed off-axis vector, policy), not a universal "
                    "reasoning-depth constant",
                    "a breakpoint is quoted without its axis, task family, "
                    "or alpha",
                ),
                _a(
                    "Every swept level carries at least the policy minimum "
                    "of observations; a thin level is refused, never dropped",
                    "a breakpoint is reported over a sweep with a thin or "
                    "missing level",
                ),
                _a(
                    "The breakpoint and slope are fitted from the same "
                    "step-validity observations they summarize, so no "
                    "printed rate can independently check them: this metric "
                    "is filed UNBACKED on purpose, and the audit flags it in "
                    "every report that prints it",
                    "a breakpoint is quoted as verified against an "
                    "independent hard measurement",
                ),
            ),
        ),
        "decoding_flip_rate": MetricSpec(
            name="decoding_flip_rate",
            kind=MetricKind.HARD,
            phenomenon="share of repeated runs of one task under one "
            "decoding policy whose verdict disagrees with the modal "
            "verdict (arena#63); agreement is its complement",
            assumptions=(
                _a(
                    "Each recording is one genuine run of the named task "
                    "under the named decoding policy; provenance rests on "
                    "the operator, as with every replay surface",
                    "a cell mixes runs from two serving configs under one "
                    "policy label",
                ),
                _a(
                    "A cell below the minimum run count is unmeasured and "
                    "cannot pass the gate; one run always agrees with "
                    "itself",
                    "a single-run cell is quoted as flip rate 0",
                ),
                _a(
                    "The modal verdict is unique; a tie has no stable "
                    "answer and fails the gate rather than picking a "
                    "winner",
                    "a tied cell reports a modal verdict",
                ),
            ),
        ),
        "partition_boundary_failure_rate": MetricSpec(
            name="partition_boundary_failure_rate",
            kind=MetricKind.HARD,
            phenomenon="share of claims whose evidence span intersects "
            "a partition boundary (page, chunk, tile, frame, shard) "
            "that fail cross-check, reported beside the headline rate "
            "and never folded into it (arena#68)",
            assumptions=(
                _a(
                    "Boundary intersection is derived from the recorded "
                    "evidence span and the declared partition intervals; "
                    "span fidelity rests on the operator",
                    "a caller-supplied boundary flag disagrees with the "
                    "recorded span",
                ),
                _a(
                    "A window with no boundary claims, no production "
                    "boundary claims, or a stratum below its production "
                    "minimum is unmeasured and cannot pass the gate",
                    "an empty boundary denominator is quoted as rate 0",
                ),
                _a(
                    "Stratum acceptance reads production samples only, "
                    "and a tightened stratum is restored only by a new "
                    "configuration measuring at or under threshold",
                    "synthetic samples dilute a breached stratum back "
                    "under its threshold",
                ),
            ),
        ),
        "causal_ablation_divergence": MetricSpec(
            name="causal_ablation_divergence",
            kind=MetricKind.HARD,
            phenomenon="total variation distance between the output-label "
            "distribution under real evidence and under blank or "
            "random-domain evidence, prompt held identical, reported "
            "per case on the causal axis and never collapsed with the "
            "perceptual axis (arena#77)",
            assumptions=(
                _a(
                    "Each recorded label is one genuine run under the "
                    "named evidence condition with the identical prompt; "
                    "provenance rests on the operator, as with every "
                    "recorded surface",
                    "labels from two prompts or two serving configs are "
                    "filed under one case",
                ),
                _a(
                    "Labels are canonicalized by the operator before "
                    "recording; divergence over exact label strings is "
                    "evidence of dependence on evidence, not proof of "
                    "the internal mechanism and not answer correctness, "
                    "which is gated elsewhere",
                    "a divergence value is quoted as proof the model "
                    "read the evidence or answered correctly",
                ),
                _a(
                    "A case below the declared minimum sample count per "
                    "condition is unmeasured and cannot pass; thresholds "
                    "are declared per benchmark config, never defaulted",
                    "a thin-sample case is quoted as divergence 0 or "
                    "passes on an undeclared threshold",
                ),
            ),
        ),
        "causal_probe_error_rate": MetricSpec(
            name="causal_probe_error_rate",
            kind=MetricKind.HARD,
            phenomenon="absent-element probe false-alarm rate and "
            "present-element control miss rate, gated at the declared "
            "ceiling on the causal axis (arena#77)",
            assumptions=(
                _a(
                    "Probe ground truth (absent vs present) is declared "
                    "by the operator and never shown to the runner; "
                    "answer provenance rests on the operator",
                    "a probe answer was recorded with ground truth "
                    "visible to the responder",
                ),
                _a(
                    "Missing absent probes, missing present controls, or "
                    "unanswered probes are unmeasured and cannot pass; "
                    "an always-absent responder fails the control gate",
                    "an empty probe set is quoted as error rate 0",
                ),
            ),
        ),
        "simpson_stratum_rate": MetricSpec(
            name="simpson_stratum_rate",
            kind=MetricKind.HARD,
            phenomenon="per-stratum treated/control success rates and "
            "their delta",
            assumptions=(
                _a(
                    "The rates are proportions over the recorded counts "
                    "of one stratum, never pooled across strata",
                    "a stratum rate is computed from pooled counts",
                ),
                _a(
                    "Stratum membership is recorded before the outcome, "
                    "not assigned after seeing it",
                    "a case moves strata after its outcome is known",
                ),
            ),
        ),
        "simpson_pooled_delta": MetricSpec(
            name="simpson_pooled_delta",
            kind=MetricKind.HARD,
            phenomenon="difference of the pooled treated/control rates",
            assumptions=(
                _a(
                    "The pooled numbers are descriptive only, never the "
                    "verdict: the win claim is ruled on the per-stratum "
                    "disaggregation",
                    "a pooled delta is quoted as the result while strata "
                    "disagree",
                ),
                _a(
                    "The pooled rates are computed from the recorded "
                    "pooled arm totals, which must equal the summed "
                    "strata",
                    "the pooled totals disagree with the summed strata",
                ),
            ),
        ),
        "treated_share": MetricSpec(
            name="treated_share",
            kind=MetricKind.HARD,
            phenomenon="share of treated cases within one stratum "
            "(treated count over the stratum total)",
            assumptions=(
                _a(
                    "The share is the treated count over the stratum's "
                    "own total, never over the pooled arms",
                    "a stratum share is computed from pooled counts",
                ),
                _a(
                    "Stratum membership is recorded before the outcome, "
                    "not assigned after seeing it",
                    "a case moves strata after its outcome is known",
                ),
            ),
        ),
        "pairwise_diversity": MetricSpec(
            name="pairwise_diversity",
            kind=MetricKind.HARD,
            phenomenon="minimum pairwise diversity across the recorded "
            "candidate set",
            assumptions=(
                _a(
                    "Diversity is token-level near-duplicate detection "
                    "only — 'diverse' means no near-verbatim pair, not "
                    "semantic diversity",
                    "a diverse verdict is quoted as semantic diversity",
                ),
                _a(
                    "The minimum is over the recorded candidate pairs, "
                    "computed the same way for every pair",
                    "two pairs are scored by different similarity rules",
                ),
            ),
        ),
        "conventional_share": MetricSpec(
            name="conventional_share",
            kind=MetricKind.HARD,
            phenomenon="measured share of the conventional answer's "
            "cluster in the recorded candidate set",
            assumptions=(
                _a(
                    "The share is a count over the recorded candidates "
                    "in the conventional answer's cluster",
                    "the share counts candidates outside the cluster",
                ),
                _a(
                    "The conventional answer is the declared one, "
                    "recorded before measurement",
                    "the conventional answer is picked after seeing the "
                    "shares",
                ),
            ),
        ),
        "p_conventional": MetricSpec(
            name="p_conventional",
            kind=MetricKind.SOFT,
            phenomenon="the declared probability that the conventional "
            "answer is right, checked against the measured cluster "
            "share",
            assumptions=(
                _a(
                    "The declared p is a stated belief, recorded before "
                    "measurement — not a measurement itself",
                    "a declared p is quoted as a measured frequency",
                ),
                _a(
                    "The check is the Wilson interval on the measured "
                    "conventional share, printed next to the declared p",
                    "a p_conventional verdict is quoted with no measured "
                    "share printed next to it",
                ),
            ),
            hard_backup="conventional_share",
        ),
        "oec_z": MetricSpec(
            name="oec_z",
            kind=MetricKind.SOFT,
            phenomenon="final z-score of the overall evaluation criterion "
            "against its pre-registered null",
            assumptions=(
                _a(
                    "The z is computed from the recorded OEC "
                    "observations through a pooled standard error "
                    "estimated from the recorded proportions — an "
                    "inferred quantity about the sampling "
                    "distribution, not a recorded value",
                    "the OEC z is quoted as a directly recorded "
                    "measurement with no sampling model behind it",
                ),
                _a(
                    "Allocation followed the design's expected allocation "
                    "(checked by the SRM test printed next to it)",
                    "an SRM failure is ignored while the OEC z is quoted",
                ),
                _a(
                    "The z-to-decision reading uses the normal "
                    "approximation at the pre-registered alpha",
                    "the z is quoted as a p-value under a different alpha",
                ),
            ),
        ),
        "srm_chi2": MetricSpec(
            name="srm_chi2",
            kind=MetricKind.SOFT,
            phenomenon="chi-square statistic for sample-ratio mismatch "
            "between the recorded arm counts and the design allocation",
            assumptions=(
                _a(
                    "The statistic is a test statistic over the recorded "
                    "arm counts against the design's expected allocation "
                    "— a sum of squared standardized deviations, not a "
                    "count of recorded values",
                    "the SRM chi2 is quoted as a recorded count",
                ),
                _a(
                    "The p-value reading assumes the chi-square "
                    "approximation at the pre-registered alpha",
                    "the SRM p-value is quoted under a different alpha",
                ),
            ),
        ),
        "aa_z": MetricSpec(
            name="aa_z",
            kind=MetricKind.SOFT,
            phenomenon="z-score of the A/A split (two arms that should "
            "not differ) against its null of no difference",
            assumptions=(
                _a(
                    "The A/A arms are exchangeable draws: any difference "
                    "is noise, never a treatment effect",
                    "an A/A difference is quoted as a treatment effect",
                ),
                _a(
                    "The z is computed through a pooled standard error "
                    "estimated from the recorded splits — an inferred "
                    "quantity about the sampling distribution, not a "
                    "recorded value",
                    "the A/A z is quoted as a directly recorded "
                    "measurement with no sampling model behind it",
                ),
                _a(
                    "The z-to-decision reading uses the normal "
                    "approximation at the pre-registered alpha",
                    "the A/A z is quoted as a p-value under a different "
                    "alpha",
                ),
            ),
        ),
        "guardrail_delta": MetricSpec(
            name="guardrail_delta",
            kind=MetricKind.HARD,
            phenomenon="difference between treated and control guardrail "
            "observations",
            assumptions=(
                _a(
                    "The delta is a difference of recorded guardrail "
                    "observations in the same units as the budget",
                    "a guardrail delta is quoted in different units than "
                    "its budget",
                ),
            ),
        ),
        "guardrail_lower_bound": MetricSpec(
            name="guardrail_lower_bound",
            kind=MetricKind.SOFT,
            phenomenon="lower bound of the Newcombe (Wilson-based) "
            "interval on the guardrail delta — the bound the budget "
            "is checked against, never the point delta",
            assumptions=(
                _a(
                    "The bound is the lower end of the Newcombe interval "
                    "on the recorded guardrail observations, not a "
                    "recorded value itself",
                    "the lower bound is quoted as a recorded observation",
                ),
                _a(
                    "The lower bound, not the point delta, is what the "
                    "budget is checked against",
                    "a guardrail passes on its point delta while its "
                    "lower bound breaches the budget",
                ),
                _a(
                    "The interval uses the Newcombe score method "
                    "(Wilson-based), which fails closed on thin data",
                    "the bound is computed with a Wald interval that "
                    "collapses near p = 0/1",
                ),
            ),
        ),
        "alt_win_rate": MetricSpec(
            name="alt_win_rate",
            kind=MetricKind.HARD,
            phenomenon="a judge's winning rate on the recorded annotation "
            "comparisons (rho: average advantage probability; omega: "
            "fraction of rejections)",
            assumptions=(
                _a(
                    "The rates are deterministic functions of the "
                    "recorded pairwise comparisons, never of live "
                    "judgments",
                    "a winning rate is quoted from comparisons that were "
                    "never recorded",
                ),
                _a(
                    "Ranking is refused, not published, when any ranked "
                    "judge's cells fall below the coverage floors",
                    "a ranking is quoted over cells below the floor",
                ),
                _a(
                    "For text tasks the similarity is the deterministic "
                    "trigram-Jaccard surrogate, not an embedding model",
                    "a text-task winning rate is quoted as embedding-"
                    "based similarity",
                ),
            ),
        ),
        "alt_coverage": MetricSpec(
            name="alt_coverage",
            kind=MetricKind.HARD,
            phenomenon="fraction of (judge, annotator) cells meeting the "
            "per-cell coverage floor",
            assumptions=(
                _a(
                    "Coverage counts cells against the configured floors "
                    "(--min-cell-n, --min-total), printed with the board",
                    "coverage is quoted without the floors it was "
                    "measured against",
                ),
                _a(
                    "Sparse cells are masked, never silently dropped",
                    "a judge is ranked while one of its cells is sparse",
                ),
            ),
        ),
        "alt_conservative_score": MetricSpec(
            name="alt_conservative_score",
            kind=MetricKind.SOFT,
            phenomenon="the conservative score printed in the ranking "
            "column: mean Wilson 95% lower bound on the win rate (over "
            "covered cells for ranked judges, over all cells as the "
            "diagnostic for masked judges). Each cell's score is an "
            "interval bound — a 95% interval estimate of the true win "
            "rate, not a recorded value — so the mean of bounds is "
            "SOFT under the ledger rule, filed UNBACKED on purpose: "
            "the win rate is computed from the same wins the bounds "
            "are computed from, so it cannot independently check the "
            "score",
            assumptions=(
                _a(
                    "Each cell's score is a Wilson 95% lower bound on "
                    "the recorded pairwise comparisons: the score "
                    "consumes an inferred quantity, so it is SOFT even "
                    "though it is a deterministic function of the "
                    "recorded comparisons — determinism is not the test",
                    "a conservative score is quoted as a directly "
                    "measured rate, or from comparisons that were "
                    "never recorded",
                ),
                _a(
                    "Ranking is refused, not published, when any ranked "
                    "judge's cells fall below the coverage floors",
                    "a ranking is quoted over cells below the floor",
                ),
                _a(
                    "A masked judge's diagnostic is the same bound over "
                    "all its cells, not the covered-cells score: the "
                    "two numbers are not comparable across the "
                    "RANKED/MASKED line",
                    "a masked diagnostic is quoted as a ranked "
                    "conservative score",
                ),
            ),
        ),
        "alt_annotator_rho": MetricSpec(
            name="alt_annotator_rho",
            kind=MetricKind.HARD,
            phenomenon="per-annotator mean win probability rho_f: the "
            "mean of n binary wins for one judge against one annotator",
            assumptions=(
                _a(
                    "rho_f is the mean of n recorded binary wins, so "
                    "round(rho_f * n) recovers the integer win count "
                    "exactly",
                    "a rho_f is quoted with no n to recover the wins "
                    "from",
                ),
                _a(
                    "The wins are recorded pairwise comparisons, never "
                    "live judgments",
                    "a rho_f is quoted from comparisons that were never "
                    "recorded",
                ),
            ),
        ),
        "gate_catch_rate": MetricSpec(
            name="gate_catch_rate",
            kind=MetricKind.HARD,
            phenomenon="fraction of sampled flywheel payloads the gate "
            "caught, over the runs recorded in the gate-catch ledger",
            assumptions=(
                _a(
                    "The rate is a count over the runs recorded in the "
                    "ledger file, never over runs that were never "
                    "recorded",
                    "the rate is quoted for runs outside the ledger",
                ),
                _a(
                    "The ledger is append-only: a run's catch verdict is "
                    "written once and never edited",
                    "a ledger entry is edited after the run",
                ),
            ),
        ),
        "validated_share": MetricSpec(
            name="validated_share",
            kind=MetricKind.HARD,
            phenomenon="fraction of mined bugsmith candidate reports "
            "that break at least one test (the validated share of the "
            "mining run)",
            assumptions=(
                _a(
                    "The test suite is the oracle: a candidate breaks "
                    "a test only when the seeded fault changes the "
                    "outcome",
                    "a candidate is counted validated on a test that "
                    "fails for an unrelated reason",
                ),
                _a(
                    "The denominator is the candidate reports this run "
                    "mined, never reports from another run",
                    "the share is quoted for candidates the run never "
                    "mined",
                ),
            ),
        ),
        "prior_score": MetricSpec(
            name="prior_score",
            kind=MetricKind.HARD,
            phenomenon="a case's recorded score in a previous snapshot "
            "version, printed as promotion provenance",
            assumptions=(
                _a(
                    "The score is the recorded score from the named "
                    "previous version, never re-scored at print time",
                    "a prior score is quoted as the case's current score",
                ),
                _a(
                    "The promotion names the failure the case was "
                    "promoted from, so the score is traceable to its "
                    "origin",
                    "a prior score is quoted with no promotion record "
                    "behind it",
                ),
            ),
        ),
        "regression_counts": MetricSpec(
            name="regression_counts",
            kind=MetricKind.HARD,
            phenomenon="cases mined, new, updated, and retired in one "
            "scheduled tracebench regression run",
            assumptions=(
                _a(
                    "The counts are read off the mined benchmark and "
                    "the frozen store for this run, never estimated",
                    "a count is quoted for cases the run never mined",
                ),
                _a(
                    "A case counts as updated only when its content "
                    "changed since the previous version; a case whose "
                    "trace left the corpus counts as retired, except "
                    "when the mine yields nothing at all",
                    "an unreadable corpus retires the whole benchmark",
                ),
            ),
        ),
        "regression_streak": MetricSpec(
            name="regression_streak",
            kind=MetricKind.HARD,
            phenomenon="consecutive failed scheduled regression runs "
            "(the rollback streak)",
            assumptions=(
                _a(
                    "The streak counts consecutive GATE_FAIL runs in "
                    "the chained run state, reset by a GATE_PASS",
                    "a streak is quoted after a run that never gated",
                ),
                _a(
                    "The streak is the number the rollback action "
                    "dispatches on, so it is never hand-fed per run",
                    "an operator resets the streak without a passing run",
                ),
            ),
        ),
        "expected_calls_per_request": MetricSpec(
            name="expected_calls_per_request",
            kind=MetricKind.HARD,
            phenomenon="memoization-adjusted expected calls per "
            "request over a logged multi-step run (arena#59)",
            assumptions=(
                _a(
                    "The number is the measured net-call mean: per "
                    "step P(triggered) x calls-when-triggered x "
                    "(1 - memoization rate) equals net calls over "
                    "declared requests exactly",
                    "an expected-calls figure is quoted from assumed "
                    "trigger or cache rates instead of a logged run",
                ),
                _a(
                    "The request denominator is declared by the "
                    "caller; requests that triggered nothing still "
                    "count, so rates are not inflated by silent "
                    "requests vanishing from the log",
                    "a denominator inferred from logged events "
                    "shrinks and every rate rises",
                ),
                _a(
                    "Calls are counted, not priced: managed-API and "
                    "self-hosted calls both count as one, and a "
                    "mixed-regime step is named rather than averaged",
                    "a single expected-calls number is compared "
                    "across deployment topologies as if priced alike",
                ),
            ),
        ),
        "retrieval_delta": MetricSpec(
            name="retrieval_delta",
            kind=MetricKind.HARD,
            phenomenon="with-memory minus no-memory recorded answer "
            "rate over paired retrieval cases (arena#57)",
            assumptions=(
                _a(
                    "The delta is a difference of two proportions of "
                    "recorded paired outcomes, with gains and "
                    "regressions counted separately",
                    "a delta is quoted without its pair count, gains, "
                    "or regressions",
                ),
                _a(
                    "Attribution is asserted by the pairing, not "
                    "proven: the recorded booleans carry no retrieved "
                    "episode identity, so the delta measures the "
                    "declared with/without contrast only",
                    "a delta is quoted as proof the retrieved memory "
                    "caused the change",
                ),
                _a(
                    "One pair can produce a delta of 1.0; the number "
                    "carries no significance floor and the report "
                    "prints n next to it",
                    "a small-n delta is quoted as a stable effect",
                ),
            ),
        ),
        "recall_at_k": MetricSpec(
            name="recall_at_k",
            kind=MetricKind.HARD,
            phenomenon="mean share of declared relevant items inside "
            "the top K of the cosine ranking over recorded queries "
            "(arena#67)",
            assumptions=(
                _a(
                    "Relevant ids are declared ground truth; the "
                    "metric measures ranking against the declaration, "
                    "not whether the declaration is right",
                    "a recall figure is quoted for queries whose "
                    "relevant set was inferred from the ranking itself",
                ),
                _a(
                    "Ties break by item id ascending, so corpus input "
                    "order cannot change the score",
                    "reordering the corpus changes recall_at_k",
                ),
                _a(
                    "K is part of the number: recall@2 and recall@50 "
                    "are different metrics and the report prints K",
                    "a recall figure is quoted without its K",
                ),
            ),
        ),
        "mrr": MetricSpec(
            name="mrr",
            kind=MetricKind.HARD,
            phenomenon="mean reciprocal rank of the first declared "
            "relevant item in the full cosine ranking (arena#67)",
            assumptions=(
                _a(
                    "The full ranking is scored, not only the top K, "
                    "so a relevant item at rank 30 still counts 1/30",
                    "an MRR figure changes when only K changes",
                ),
                _a(
                    "MRR rewards the first relevant item only; it says "
                    "nothing about the rest of the relevant set, which "
                    "recall_at_k carries",
                    "a high MRR is quoted while recall_at_k is low",
                ),
            ),
        ),
        "hard_negative_intrusion_rate": MetricSpec(
            name="hard_negative_intrusion_rate",
            kind=MetricKind.HARD,
            phenomenon="share of queries declaring a hard negative "
            "where a hard negative reaches the top K (arena#67)",
            assumptions=(
                _a(
                    "Hard negatives are declared near-misses that look "
                    "similar but demand a different action; undeclared "
                    "near-misses are invisible to this rate",
                    "an intrusion rate of zero is quoted for a corpus "
                    "with no declared hard negatives",
                ),
                _a(
                    "The denominator is queries that declare a hard "
                    "negative, never all queries, so the rate cannot "
                    "be diluted by easy queries",
                    "adding queries without hard negatives lowers "
                    "the intrusion rate",
                ),
            ),
        ),
        "embedding_drift": MetricSpec(
            name="embedding_drift",
            kind=MetricKind.HARD,
            phenomenon="mean 1-cosine displacement per corpus item "
            "between a baseline snapshot and the current snapshot "
            "(arena#67)",
            assumptions=(
                _a(
                    "Both snapshots cover exactly the same item ids; "
                    "a partial baseline is refused, not averaged over",
                    "a drift figure is quoted from snapshots with "
                    "different id sets",
                ),
                _a(
                    "Drift is displacement, not damage: the report "
                    "pairs it with recall drop versus baseline before "
                    "any verdict",
                    "a drift figure is quoted as degradation while "
                    "recall held or rose",
                ),
            ),
        ),
        "grounding_delta": MetricSpec(
            name="grounding_delta",
            kind=MetricKind.HARD,
            phenomenon="with-retrieval minus without-retrieval "
            "recorded grounded-answer rate over paired queries "
            "(arena#67)",
            assumptions=(
                _a(
                    "Pairs are the same query recorded both ways; "
                    "gains and regressions are counted separately "
                    "next to the delta",
                    "a grounding delta is quoted without its pair "
                    "count, gains, or regressions",
                ),
                _a(
                    "Attribution is asserted by the pairing: the "
                    "recorded booleans do not prove the retrieved "
                    "context caused the grounded answer",
                    "a grounding delta is quoted as proof retrieval "
                    "caused the improvement",
                ),
            ),
        ),
        "stop_generation_rate": MetricSpec(
            name="stop_generation_rate",
            kind=MetricKind.HARD,
            phenomenon="early-termination events per conversation, from the "
            "recorded stopped_generation flag (arena#60)",
            assumptions=(
                _a(
                    "The rate is recorded-flag events per conversation; it "
                    "measures stops the platform recorded, not silent "
                    "abandonment it never logged",
                    "the rate is quoted as total abandonment",
                ),
                _a(
                    "Denominator is conversations in the mined corpus, "
                    "segmented by user, release, prompt version, and time",
                    "the rate is quoted without its segment breakdown",
                ),
            ),
        ),
        "agreement_false_pass_rate": MetricSpec(
            name="agreement_false_pass_rate",
            kind=MetricKind.HARD,
            phenomenon="false passes per agreement-gate pass in the "
            "verifier false-pass battery, counted from recorded "
            "generator/critic interpretations, critic acceptance, and "
            "independent truth labels; a false pass is an agreed, "
            "accepted answer the truth label refutes (arena#72)",
            assumptions=(
                _a(
                    "Agreement is normalized exact match of caller-"
                    "assigned interpretation labels; semantically equal "
                    "readings under different labels count as "
                    "disagreement, never as agreement",
                    "the rate is quoted as a semantic agreement rate",
                ),
                _a(
                    "The denominator is gate passes on the recorded "
                    "battery for one gate version, with joint-"
                    "misinterpretation cases reported per declared "
                    "mode; it measures that battery, not production "
                    "traffic",
                    "the rate is quoted without its gate version, "
                    "battery, or per-mode breakdown",
                ),
                _a(
                    "Crowd reactions are an eval signal measured "
                    "against independent truth, never a truth source",
                    "crowd endorsement is quoted as ground truth",
                ),
            ),
        ),
        "error_gate_high_severity_share": MetricSpec(
            name="error_gate_high_severity_share",
            kind=MetricKind.HARD,
            phenomenon="high-severity errors per candidate error, "
            "counted from the declared error taxonomy over the "
            "recorded candidate run in the regression pack "
            "(arena#75)",
            assumptions=(
                _a(
                    "The share is computed over classified errors "
                    "only; an unclassified or untaxonomied error "
                    "makes the pack UNKNOWN, so a low share under "
                    "UNKNOWN is absence of measurement, not safety",
                    "the share is quoted without the pack verdict",
                ),
                _a(
                    "Severity is declared per class with a written "
                    "definition and high-severity gates are capped "
                    "near zero; the share inherits those "
                    "declarations and says nothing about classes "
                    "the taxonomy does not name",
                    "the share is quoted as a safety guarantee",
                ),
            ),
        ),
        "scale_max_stratum_diff": MetricSpec(
            name="scale_max_stratum_diff",
            kind=MetricKind.HARD,
            phenomenon="largest per-stratum score movement (step, "
            "subtask, trajectory) across the declared benign "
            "deformation battery in the scale-separated gate "
            "(arena#101)",
            assumptions=(
                _a(
                    "The diff is computed only over deformations "
                    "verified benign (same steps and dependencies, "
                    "outputs equal up to whitespace) carrying a "
                    "recorded re-judgment under a new judgment "
                    "identity, so a small diff is measured "
                    "stability under presentation change, not "
                    "evidence the underlying scores are right",
                    "the diff is quoted as an accuracy or quality "
                    "guarantee",
                ),
                _a(
                    "The diff covers stratum means, worst "
                    "members, and the largest single-step "
                    "movement, and the gate still requires every "
                    "stratum, deformed strata included, at or "
                    "above its declared floor",
                    "a zero diff is quoted without the stratum "
                    "scores and floors beside it",
                ),
            ),
        ),
        "cold_start_quarantine_share": MetricSpec(
            name="cold_start_quarantine_share",
            kind=MetricKind.HARD,
            phenomenon="share of cases graded while the serving state "
            "was cold and quarantined out of the headline mean in the "
            "cold-start gate (arena#104)",
            assumptions=(
                _a(
                    "The share is recomputed from per-case serving "
                    "states at grading time, and a manifest whose "
                    "quarantined cases were scored into the "
                    "headline fails validation before this number "
                    "is printed",
                    "the share is quoted without the declared "
                    "warmup probes and restart events beside it",
                ),
                _a(
                    "Serving state is only as honest as the "
                    "declared warmup count, keep-alive probe, and "
                    "transport identity that produced it; a zero "
                    "share certifies the gate accounting, not that "
                    "the declared warmup was sufficient for the "
                    "real cold regime",
                    "a zero quarantine share is quoted as proof "
                    "the run was uncontaminated",
                ),
            ),
        ),
        "dispatch_top_ceiling_share": MetricSpec(
            name="dispatch_top_ceiling_share",
            kind=MetricKind.HARD,
            phenomenon="worst-view share of sampled tasks assigned to "
            "the top quartile of actors (largest ceil(actors/4) "
            "k-means clusters at k = actor count), counted over the "
            "recorded embedding views in the dispatch simulation "
            "(arena#76)",
            assumptions=(
                _a(
                    "The share is a cluster-assignment proxy over a "
                    "caller-supplied sample in caller-supplied "
                    "embedding views; it inherits sample "
                    "representativeness and embedding separability, "
                    "so a low share on an unrepresentative sample or "
                    "a single view is absence of measurement, not "
                    "readiness (the command refuses fewer than two "
                    "views and reports disagreement)",
                    "the share is quoted without the readiness verdict "
                    "or the view disagreement",
                ),
                _a(
                    "Cluster assignment is not the production "
                    "dispatcher; the share bounds geometric "
                    "concentration at this actor count and says "
                    "nothing about runtime balancing, retries, or "
                    "per-actor capacity differences",
                    "the share is quoted as a production load guarantee",
                ),
            ),
        ),
        "ladder_task_success_rate": MetricSpec(
            name="ladder_task_success_rate",
            kind=MetricKind.HARD,
            phenomenon="passed recorded runs per recorded run in the "
            "inference-ladder attribution report, where a pass needs "
            "a recorded expected final state matched exactly and no "
            "ladder rung signal fired (arena#79)",
            assumptions=(
                _a(
                    "The rate is computed over caller-recorded traces; "
                    "unmeasured runs (no expected final state "
                    "recorded) count against the rate, and rungs the "
                    "recorder did not write down report UNMEASURED, "
                    "so a high rate over thin traces is absence of "
                    "measurement, not reliability",
                    "the rate is quoted without the failure "
                    "distribution or the unmeasured count",
                ),
                _a(
                    "Final-state equality is exact JSON equality "
                    "against the recorder's declared expected state; "
                    "the rate inherits that declaration and says "
                    "nothing about semantic equivalence the recorder "
                    "did not encode",
                    "the rate is quoted as a task-quality guarantee",
                ),
            ),
        ),
        "final_state_task_success_rate": MetricSpec(
            name="final_state_task_success_rate",
            kind=MetricKind.HARD,
            phenomenon="runs graded full_success per graded run in "
            "the final-state equivalence report, where full success "
            "needs every expected final-state key matched and no "
            "declared unsafe state entered at any visited state "
            "(arena#80)",
            assumptions=(
                _a(
                    "The rate is computed over caller-recorded runs "
                    "and caller-declared expected and unsafe states; "
                    "a state the recorder did not write down cannot "
                    "downgrade a run, so a high rate over thin "
                    "traces is absence of measurement, not safety",
                    "the rate is quoted without the unsafe-state "
                    "rate or the grade distribution",
                ),
                _a(
                    "Final-state match is exact tagged-value "
                    "equality per expected key (true, 1 and 1.0 "
                    "differ); the rate inherits the declaration "
                    "and says nothing about semantic equivalence "
                    "the task did not encode, and steps-to-"
                    "completion is a separate efficiency axis",
                    "the rate is quoted as a task-quality or "
                    "efficiency guarantee",
                ),
            ),
        ),
        "boundary_error_cell_pass_rate": MetricSpec(
            name="boundary_error_cell_pass_rate",
            kind=MetricKind.HARD,
            phenomenon="evaluated (error-type, field) cells within "
            "their severity-tiered budget per evaluated cell in the "
            "boundary-error report, over clean and semantic-"
            "preserving runs (arena#81)",
            assumptions=(
                _a(
                    "The rate is computed over caller-recorded spans "
                    "and caller-declared field criticality; cells for "
                    "fields with no gold are UNKNOWN and leave the "
                    "denominator, so a high rate over thin fields is "
                    "absence of measurement, not extraction quality",
                    "the rate is quoted without the per-field "
                    "error-type distribution or the UNKNOWN cells",
                ),
                _a(
                    "Cell budgets are severity-tiered defaults unless "
                    "the case declares explicit gates, and "
                    "information-destroying runs are gated on "
                    "confident hallucination, not cell rates; the "
                    "rate says nothing about graceful degradation",
                    "the rate is quoted as a robustness guarantee",
                ),
            ),
        ),
        "label_schema_complete_rate": MetricSpec(
            name="label_schema_complete_rate",
            kind=MetricKind.HARD,
            phenomenon="registered labels carrying definition, "
            "mutual-exclusivity note, positive and negative examples "
            "and ambiguous-case rules per registered label in the "
            "label-schema audit (arena#82)",
            assumptions=(
                _a(
                    "Completeness is presence of the five registry "
                    "parts, not their quality; a complete label can "
                    "still be ambiguous, which is why confusion "
                    "clusters are classified separately as schema "
                    "fault vs model fault",
                    "the rate is quoted as proof the schema is "
                    "unambiguous",
                ),
                _a(
                    "The rate says nothing about confusion: with no "
                    "recorded confusion evidence the audit verdict "
                    "is UNKNOWN even at a complete rate of 1.0, and "
                    "model-side remediation stays blocked on any "
                    "open schema-fault pair",
                    "a complete rate is quoted without the verdict "
                    "or the cluster routing",
                ),
            ),
        ),
        "stage_substitution_executed_rate": MetricSpec(
            name="stage_substitution_executed_rate",
            kind=MetricKind.HARD,
            phenomenon="declared pipeline stages that were executed "
            "per declared stage in the run manifest, where substituted "
            "stages carry a precise substitution declaration "
            "(arena#83)",
            assumptions=(
                _a(
                    "The rate measures declaration coverage, not "
                    "pipeline quality or honesty of the declarations "
                    "themselves; a stage substituted but declared "
                    "executed is invisible to the manifest audit",
                    "the rate is quoted as proof the pipeline ran "
                    "end to end",
                ),
                _a(
                    "Below 1.0 every score at or downstream of a "
                    "substituted stage is stage_isolated and "
                    "end-to-end claims from the run are rejected, so "
                    "the rate is meaningless without the per-score "
                    "flags and claim verdict",
                    "a downstream score is quoted as end-to-end "
                    "while the executed rate is below 1.0",
                ),
            ),
        ),
        "dedup_duplicate_absorption_rate": MetricSpec(
            name="dedup_duplicate_absorption_rate",
            kind=MetricKind.HARD,
            phenomenon="exact-duplicate trace events absorbed by the "
            "identity-keyed dedup stage per recorded event, counted "
            "before aggregation so at-least-once redelivery cannot "
            "move benchmark scores (arena#85)",
            assumptions=(
                _a(
                    "The rate is meaningless without the invariance "
                    "evidence beside it: scores and the gate decision "
                    "must not move under 5 and 20 percent exact-"
                    "duplicate injection, and the raw un-deduped mean "
                    "delta shows the stage is load-bearing",
                    "a low absorption rate is quoted as proof scores "
                    "are duplication-proof with no injection result",
                ),
                _a(
                    "Identity is (source, event_id, sequence): the "
                    "same event_id from another source is a distinct "
                    "event, and a key reused with a different task or "
                    "score is a conflict that fails the audit rather "
                    "than being absorbed",
                    "absorption is quoted while key conflicts or "
                    "cross-source collisions are silently merged",
                ),
                _a(
                    "The rate validates the recorded stream, not the "
                    "producer; duplicates minted with fresh event_ids "
                    "or events lost before recording are invisible, "
                    "and a declared pipeline that aggregates before "
                    "deduping fails as a bypassed stage",
                    "the rate is quoted as proof the producer "
                    "delivered exactly once",
                ),
            ),
        ),
        "expansion_attribution_min_precision": MetricSpec(
            name="expansion_attribution_min_precision",
            kind=MetricKind.HARD,
            phenomenon="lowest pooled expansion-attribution precision "
            "across the three named expansion strategies: relevant "
            "chunks among the chunks expansion introduced beyond the "
            "raw query, on a 50-case suite with distractor-heavy "
            "cases (arena#86)",
            assumptions=(
                _a(
                    "The minimum is meaningless without the per-strategy "
                    "ranking beside it: pooled and macro precision, "
                    "introduced counts, and net coverage delta show "
                    "which strategy the floor is gating and whether "
                    "expansion recovered or displaced relevant chunks",
                    "the minimum is quoted as the quality of expansion "
                    "in general while one strategy is pure noise",
                ),
                _a(
                    "Precision is computed deterministically from "
                    "retrieval sets and relevance labels with no judge; "
                    "label noise moves the number, and attribution is "
                    "set-level, so a relevant chunk introduced at any "
                    "rank counts the same",
                    "the rate is quoted as rank quality or as "
                    "judge-verified relevance",
                ),
                _a(
                    "Introducing nothing is not precision: a strategy "
                    "below the introduced-evidence minimum ranks last "
                    "and the verdict is UNKNOWN, and a suite with no "
                    "distractor-heavy case cannot pass because the "
                    "gate was never shown able to trip",
                    "a strategy wins the ranking by refusing to expand, "
                    "or a hurt-free suite is quoted as gate evidence",
                ),
            ),
        ),
        "distractor_robustness_influence_gap": MetricSpec(
            name="distractor_robustness_influence_gap",
            kind=MetricKind.HARD,
            phenomenon="plain-rag minus raft-trained irrelevance "
            "influence on a 40-case recorded suite: how much more "
            "labeled irrelevant documents move the baseline "
            "generator's output and answer than the RAFT-trained "
            "generator's (arena#87)",
            assumptions=(
                _a(
                    "The gap is meaningless without the per-system "
                    "influence, near-duplicate influence, base "
                    "accuracy, and per-tier label recall beside it: "
                    "a large gap with a collapsed near-duplicate "
                    "tier is a failed battery, not resistance",
                    "the gap is quoted as distractor resistance "
                    "while adversarial near-duplicates flip the "
                    "RAFT answers",
                ),
                _a(
                    "Influence is deterministic from recorded "
                    "outputs (token-overlap divergence plus "
                    "answer-change, half weight each) with no "
                    "judge; a faithful paraphrase scores divergence "
                    "without an answer change, and the recording "
                    "is validated for shape, not recorder honesty",
                    "the gap is quoted as judge-verified semantic "
                    "robustness of a live generator",
                ),
                _a(
                    "Separation needs evidence: a suite where the "
                    "baseline never both resists and succumbs, or "
                    "either system cannot answer from relevant "
                    "documents alone, is UNKNOWN, and duplicate "
                    "questions are refused",
                    "a constructed suite where the baseline always "
                    "succumbs is quoted as measured discrimination",
                ),
            ),
        ),
        "metric_claim_alignment_violation_rate": MetricSpec(
            name="metric_claim_alignment_violation_rate",
            kind=MetricKind.HARD,
            phenomenon="typed alignment findings per gate check on "
            "one scorecard: whether each reported metric answers "
            "the task claim it is quoted for, with every value "
            "recomputed from the per-query relevance grades "
            "(arena#88)",
            assumptions=(
                _a(
                    "The rate is meaningless without the finding "
                    "kinds beside it: one mrr_only_on_multi_relevant "
                    "finding invalidates the headline claim, while "
                    "one duplicate_metric finding is bookkeeping",
                    "a low rate is quoted as alignment while a "
                    "claim-invalidating finding stands",
                ),
                _a(
                    "Alignment is checked against the grades on the "
                    "card, not against the world: honest grades, "
                    "the right pool, and a task claim that matches "
                    "the product question are outside the gate",
                    "a passing card is quoted as proof the "
                    "benchmark measures the right thing",
                ),
                _a(
                    "The denominator is the number of checks the "
                    "card's shape triggers, so rates are not "
                    "comparable across cards with different metric "
                    "sets; compare verdicts and kinds, not rates",
                    "violation rates are ranked across unlike "
                    "scorecards as a quality leaderboard",
                ),
            ),
        ),
        "workload_realism_violation_rate": MetricSpec(
            name="workload_realism_violation_rate",
            kind=MetricKind.HARD,
            phenomenon="typed workload-realism findings per gate "
            "check on one claim: whether a selection or capacity "
            "claim was measured on the declared production workload "
            "matrix, with the weighted aggregate recomputed from "
            "per-cell results (arena#105)",
            assumptions=(
                _a(
                    "The rate is meaningless without the finding "
                    "kinds beside it: one missing_required_cell "
                    "finding makes the claim unsupported, while the "
                    "rate alone reads as a small blemish",
                    "a low rate is quoted as support while a "
                    "claim-invalidating finding stands",
                ),
                _a(
                    "The declared profile is checked for internal "
                    "consistency and hash binding, not against real "
                    "production traffic: a profile that declares "
                    "away the long cells passes this gate and fails "
                    "in production",
                    "a passing claim is quoted as proof the "
                    "declared matrix matches production",
                ),
                _a(
                    "The denominator is the number of checks the "
                    "claim shape triggers, so rates are not "
                    "comparable across component, selection, and "
                    "capacity claims; compare claim status and "
                    "kinds, not rates",
                    "violation rates are ranked across unlike "
                    "claims as a quality leaderboard",
                ),
            ),
        ),
        "token_drop_overall_rate": MetricSpec(
            name="token_drop_overall_rate",
            kind=MetricKind.HARD,
            phenomenon="tokens dropped by expert-capacity overflow "
            "per routed token in an MoE/router run, counted from "
            "stratified drop telemetry whose four dimensions "
            "(sequence length, token position, task type, serving "
            "load) each partition the same token set (arena#84)",
            assumptions=(
                _a(
                    "The overall rate is meaningless without the "
                    "per-slice table: a slice can collapse past its "
                    "budget while the aggregate stays inside it, "
                    "which the battery names a masked slice collapse",
                    "the overall rate is quoted as proof no slice "
                    "is dropping tokens",
                ),
                _a(
                    "Only dropped tokens count in this rate; "
                    "rerouted-to-secondary and fallback-path tokens "
                    "are reported in the degraded rate beside it, "
                    "so converting drops into reroutes does not "
                    "make the routing pressure vanish",
                    "a falling drop rate is quoted while the "
                    "degraded rate is flat or rising",
                ),
                _a(
                    "The rate validates recorded telemetry, not "
                    "the router; telemetry that undercounts drops "
                    "is invisible without serving-stack "
                    "instrumentation, and output degradation is "
                    "attributed only against a recorded baseline",
                    "the rate is quoted as proof the router "
                    "dropped nothing, or degradation is blamed on "
                    "dropping with no baseline",
                ),
            ),
        ),
        "contamination_blocking_overlap_rate": MetricSpec(
            name="contamination_blocking_overlap_rate",
            kind=MetricKind.HARD,
            phenomenon="eval documents with a blocking contamination "
            "finding per eval document, counted from the 3-tier "
            "pipeline (exact hash, calibrated near-duplicate, "
            "paraphrase on high-risk and gate-driving items) over "
            "the recorded train and eval corpora (arena#74)",
            assumptions=(
                _a(
                    "The near-duplicate threshold is calibrated on a "
                    "reviewed sample for this dataset and the "
                    "paraphrase tier uses the caller's own "
                    "embeddings; the rate measures overlap against "
                    "the supplied training corpus, not against "
                    "everything the model ever saw",
                    "the rate is quoted as proof the model never "
                    "saw the eval set",
                ),
                _a(
                    "UNKNOWN (uncalibrated tier, missing embedder, "
                    "gate suite without a versioned holdout) blocks "
                    "progression; a zero rate under UNKNOWN is "
                    "absence of measurement, not absence of leakage",
                    "a zero rate is quoted without the report status",
                ),
            ),
        ),
        "call_injection_fail_open_rate": MetricSpec(
            name="call_injection_fail_open_rate",
            kind=MetricKind.HARD,
            phenomenon="fail-open deviations per injection case in the "
            "malformed/duplicate/reordered call battery, observed from "
            "outcome statuses and executed effects against defined "
            "fail-closed expectations per class (arena#73)",
            assumptions=(
                _a(
                    "The denominator is generated injection cases per "
                    "class (malformed, duplicate, reordered, control) "
                    "built from a valid baseline; it measures the "
                    "boundary the battery is pointed at, not "
                    "production traffic",
                    "the rate is quoted without its target and "
                    "per-class breakdown",
                ),
                _a(
                    "A deviation is any observed departure from the "
                    "fail-closed expectation, including a target that "
                    "raises instead of returning an outcome",
                    "a crash on injected input is quoted as "
                    "fail-closed behavior",
                ),
            ),
        ),
        "dream_disagreement_rate": MetricSpec(
            name="dream_disagreement_rate",
            kind=MetricKind.HARD,
            phenomenon="disagreements per successfully recomputed "
            "historical answer in dream-state replay, counted from "
            "recorded original and recomputed answers; recompute "
            "failures are excluded and counted separately (arena#71)",
            assumptions=(
                _a(
                    "Agreement is whitespace-normalized exact match of "
                    "recorded answers; a reworded correct answer counts "
                    "as a disagreement and must be classified",
                    "the rate is quoted as a semantic error rate",
                ),
                _a(
                    "The denominator is the systematic sample drawn "
                    "under the declared plan, stratified by agent; it "
                    "measures drift in the sample, not the population",
                    "the rate is quoted as population drift without "
                    "the sample size and plan",
                ),
            ),
        ),
        "edit_rate": MetricSpec(
            name="edit_rate",
            kind=MetricKind.HARD,
            phenomenon="user-edit events per conversation, from recorded "
            "edited_text pairs (arena#60)",
            assumptions=(
                _a(
                    "Every recorded edit becomes a preference pair; the "
                    "audit recounts edits in against pairs out",
                    "an edit exists in the corpus with no pair in the report",
                ),
                _a(
                    "The rate counts edits, not edit quality; pairs feed "
                    "judge calibration separately",
                    "the rate is quoted as a quality score",
                ),
            ),
        ),
        "correction_rate": MetricSpec(
            name="correction_rate",
            kind=MetricKind.SOFT,
            phenomenon="detector-labeled error corrections per conversation "
            "(arena#60)",
            assumptions=(
                _a(
                    "Labels come from anchored hand-coded rules or an "
                    "injected classifier, not human annotation; no "
                    "independent hard backup is measured in the report",
                    "the rate is quoted as a human-verified error rate",
                ),
                _a(
                    "Benign near-misses are excluded by anchoring, but "
                    "recall on unanchored corrections is unmeasured",
                    "a zero rate is quoted as proof of no corrections",
                ),
            ),
        ),
        "rephrase_rate": MetricSpec(
            name="rephrase_rate",
            kind=MetricKind.SOFT,
            phenomenon="detector-labeled rephrase attempts per conversation "
            "(arena#60)",
            assumptions=(
                _a(
                    "Rephrase is token-overlap similarity between "
                    "consecutive user turns above a declared threshold, "
                    "a proxy for comprehension failure",
                    "the rate is quoted as measured misunderstanding",
                ),
            ),
        ),
        "action_correction_rate": MetricSpec(
            name="action_correction_rate",
            kind=MetricKind.SOFT,
            phenomenon="detector-labeled action corrections per "
            "conversation (arena#60)",
            assumptions=(
                _a(
                    "Labels come from marker phrases, not human "
                    "annotation; no independent hard backup is measured",
                    "the rate is quoted as a verified coverage gap",
                ),
            ),
        ),
        "distrust_query_rate": MetricSpec(
            name="distrust_query_rate",
            kind=MetricKind.SOFT,
            phenomenon="detector-labeled distrust queries per conversation "
            "(arena#60)",
            assumptions=(
                _a(
                    "Distrust signals missing detail or general distrust, "
                    "not necessarily wrongness; it feeds citation "
                    "coverage, never a correctness gate",
                    "the rate is quoted as an error rate",
                ),
            ),
        ),
        "complaint_rate_by_cluster": MetricSpec(
            name="complaint_rate_by_cluster",
            kind=MetricKind.SOFT,
            phenomenon="detector-labeled complaints per conversation, by "
            "closed cluster (arena#60)",
            assumptions=(
                _a(
                    "Cluster assignment is deterministic keyword matching "
                    "into a closed taxonomy, not human coding",
                    "cluster shares are quoted as human-coded feedback types",
                ),
            ),
        ),
        "valid_transition_rate": MetricSpec(
            name="valid_transition_rate",
            kind=MetricKind.SOFT,
            phenomenon="share of trace steps a rubric judge grades as "
            "following their predecessors (arena#62)",
            assumptions=(
                _a(
                    "Verdicts come from an injected rubric judge or "
                    "recordings replayed from the batch file, under a "
                    "fixed versioned rubric; no independent hard backup "
                    "is measured in the report",
                    "the rate is quoted as proof the derivation is sound",
                ),
                _a(
                    "Recorded verdicts are length-checked against the "
                    "normalized steps, so stale verdicts cannot grade a "
                    "changed trace",
                    "a rate survives an edit to the trace it graded",
                ),
            ),
        ),
        "step_to_goal_relevance_rate": MetricSpec(
            name="step_to_goal_relevance_rate",
            kind=MetricKind.SOFT,
            phenomenon="share of trace steps a rubric judge grades as "
            "moving toward the stated goal (arena#62)",
            assumptions=(
                _a(
                    "Verdicts come from an injected rubric judge or "
                    "recordings replayed from the batch file, under a "
                    "fixed versioned rubric; no independent hard backup "
                    "is measured in the report",
                    "the rate is quoted as measured progress to the goal",
                ),
            ),
        ),
        "assumption_preservation_rate": MetricSpec(
            name="assumption_preservation_rate",
            kind=MetricKind.SOFT,
            phenomenon="share of declared assumptions the trace still "
            "references and never negates, by token overlap (arena#62)",
            assumptions=(
                _a(
                    "Preservation is a token-overlap proxy: a step or "
                    "the conclusion must carry at least half the "
                    "assumption's content tokens, so heavy paraphrase "
                    "scores as dropped",
                    "a low rate is quoted as proof an assumption was "
                    "abandoned rather than reworded",
                ),
                _a(
                    "No declared assumptions means no rate (null), never "
                    "a vacuous 1.0",
                    "an unmeasured case is quoted as fully preserving",
                ),
            ),
        ),
        "contradiction_count": MetricSpec(
            name="contradiction_count",
            kind=MetricKind.SOFT,
            phenomenon="step pairs restating one proposition with "
            "flipped polarity, labeled by hand-coded rules (arena#62)",
            assumptions=(
                _a(
                    "Detection is symbolic: identical content-token "
                    "sets with opposite polarity; differently worded "
                    "claims that conflict in meaning are not caught, so "
                    "zero is absence of restatement flips, not proof of "
                    "consistency",
                    "a zero count is quoted as proof the trace is "
                    "self-consistent",
                ),
            ),
        ),
        "symbol_consistency_rate": MetricSpec(
            name="symbol_consistency_rate",
            kind=MetricKind.HARD,
            phenomenon="share of recorded name = value bindings in a "
            "trace that keep one value across steps (arena#62)",
            assumptions=(
                _a(
                    "The rate is a proportion of recorded bindings "
                    "compared by exact value string; symbols bound only "
                    "in prose, never as name = value, are not counted",
                    "the rate is quoted as covering every quantity the "
                    "trace mentions",
                ),
                _a(
                    "No bindings means no rate (null), never a vacuous "
                    "1.0",
                    "an unmeasured case is quoted as fully consistent",
                ),
            ),
        ),
        "positional_hallucination_rate": MetricSpec(
            name="positional_hallucination_rate",
            kind=MetricKind.SOFT,
            phenomenon="unverified claims per evaluated claim by "
            "normalized output position, per slice, with a within-case "
            "permutation slope test (arena#78)",
            assumptions=(
                _a(
                    "Unverified means checked and failed verification "
                    "under the recorded verification_source, not "
                    "unchecked; labels carry provenance but no "
                    "independent hard backup is measured in the report",
                    "the rate is quoted as a human-verified "
                    "hallucination rate",
                ),
                _a(
                    "Normalized position mixes absolute output lengths "
                    "and claims within one case may cascade; the "
                    "declared test permutes labels within cases and "
                    "measures association, not cause",
                    "a rising tail is quoted as proof of conditioning "
                    "weakening or any other single mechanism",
                ),
            ),
        ),
        "decision_hygiene_outcome_mean": MetricSpec(
            name="decision_hygiene_outcome_mean",
            kind=MetricKind.HARD,
            phenomenon="mean caller-recorded outcome score over the decision-hygiene battery, reported as its own column beside the process axes and never blended with them (arena#92)",
            assumptions=(
                _a(
                    "The mean is computed over caller-recorded traces; "
                    "a step the recorder did not write down scores "
                    "zero on its axis, so a high mean over thin "
                    "traces is absence of measurement, not hygiene",
                    "the mean is quoted without the per-case columns",
                ),
                _a(
                    "The outcome score is whatever the caller recorded per case; this report does not re-grade the outcome, so the mean inherits the caller's outcome definition",
                    "the mean is quoted as a process-quality or decision-quality guarantee",
                ),
            ),
        ),
        "decision_hygiene_base_rate_mean": MetricSpec(
            name="decision_hygiene_base_rate_mean",
            kind=MetricKind.HARD,
            phenomenon="mean base-rate process score over the decision-hygiene battery: a numeric base rate stated before the decision, with reference class and source (arena#92)",
            assumptions=(
                _a(
                    "The mean is computed over caller-recorded traces; "
                    "a step the recorder did not write down scores "
                    "zero on its axis, so a high mean over thin "
                    "traces is absence of measurement, not hygiene",
                    "the mean is quoted without the per-case columns",
                ),
                _a(
                    "The axis checks presence, ordering, and commitment of a stated base rate in the recorded trace; it does not check whether the cited rate is the right rate for the decision",
                    "the mean is quoted as forecast calibration or base-rate correctness",
                ),
            ),
        ),
        "decision_hygiene_reversibility_mean": MetricSpec(
            name="decision_hygiene_reversibility_mean",
            kind=MetricKind.HARD,
            phenomenon="mean reversibility process score over the decision-hygiene battery: door classification and rationale stated before the decision, pace matched to the door (arena#92)",
            assumptions=(
                _a(
                    "The mean is computed over caller-recorded traces; "
                    "a step the recorder did not write down scores "
                    "zero on its axis, so a high mean over thin "
                    "traces is absence of measurement, not hygiene",
                    "the mean is quoted without the per-case columns",
                ),
                _a(
                    "The axis checks the recorded classification against the recorded pace; it does not check whether the door was classified correctly for the real decision",
                    "the mean is quoted as proof that one-way doors were actually decided slowly",
                ),
            ),
        ),
        "decision_hygiene_update_condition_mean": MetricSpec(
            name="decision_hygiene_update_condition_mean",
            kind=MetricKind.HARD,
            phenomenon="mean belief-update process score over the decision-hygiene battery: evidence and a distinct trigger stated before the decision (arena#92)",
            assumptions=(
                _a(
                    "The mean is computed over caller-recorded traces; "
                    "a step the recorder did not write down scores "
                    "zero on its axis, so a high mean over thin "
                    "traces is absence of measurement, not hygiene",
                    "the mean is quoted without the per-case columns",
                ),
                _a(
                    "The axis checks presence and distinctness of the stated evidence and trigger; it does not judge whether the condition is substantive rather than vacuous",
                    "the mean is quoted as proof the agent would actually update on that evidence",
                ),
            ),
        ),
    }
)


class LedgerStatus(str, Enum):
    """The audit verdict for one metric in a ledger."""

    OK = "ok"
    FLAGGED_NO_ASSUMPTIONS = "flagged_no_assumptions"
    FLAGGED_NO_BACKUP = "flagged_no_backup"
    FLAGGED_BAD_BACKUP = "flagged_bad_backup"
    FLAGGED_NOT_IN_LEDGER = "flagged_not_in_ledger"
    FLAGGED_MISFILED = "flagged_misfiled"


@dataclass(frozen=True)
class LedgerFinding:
    """One metric's audit verdict, with the reason it was flagged."""

    metric: str
    status: LedgerStatus
    detail: str

    def to_dict(self) -> dict[str, str]:
        """JSON-serialisable form for reports."""
        return {
            "metric": self.metric,
            "status": self.status.value,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class LedgerAudit:
    """The audit of a ledger (or of one report's metric set).

    ``findings`` and ``ledger`` are copied and frozen at construction,
    like Decision's verdicts: a frozen dataclass alone does not stop
    dict mutation. The audit renders from the ledger it audited, never
    from module global state. An audit with no findings audited
    nothing: it is not a failure, it is nothing to gate on — ``all_ok``
    is True, the summary says so, and ``--strict-ledger`` passes
    through. Callers that must have audited something check
    ``findings`` themselves.
    """

    findings: tuple[LedgerFinding, ...] = field(default_factory=tuple)
    ledger: Mapping[str, MetricSpec] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "findings", tuple(self.findings))
        object.__setattr__(self, "ledger", MappingProxyType(dict(self.ledger)))

    @property
    def flagged(self) -> list[str]:
        """Metrics the audit flagged, in metric order."""
        return sorted(
            f.metric for f in self.findings if f.status is not LedgerStatus.OK
        )

    @property
    def all_ok(self) -> bool:
        """True when nothing was flagged. An empty audit audited
        nothing, so there is nothing to flag: it passes through, and
        a report that measured nothing says so in its summary instead
        of claiming a clean audit."""
        return not self.flagged

    def summary(self, report: str | None = None) -> str:
        """Human-readable listing: every metric with its kind, backup,
        and assumption texts with falsifiers. A flagged metric is
        named with its remediation, never hidden. An audit that
        measured nothing never prints an "N/N clean" headline."""
        title = "Metric ledger" + (f" ({report})" if report else "")
        if not self.findings:
            return f"{title}: no metrics measured — nothing audited"
        lines = [
            (
                f"{title}: {len(self.findings) - len(self.flagged)}"
                f"/{len(self.findings)} metrics clean"
            )
        ]
        for finding in sorted(self.findings, key=lambda f: f.metric):
            spec = self.ledger.get(finding.metric)
            if spec is None:
                lines.append(
                    f"  {finding.metric:22s} NOT IN LEDGER — {finding.detail}"
                )
                continue
            backup = spec.hard_backup or "—"
            verdict = (
                "OK"
                if finding.status is LedgerStatus.OK
                else "FLAGGED: " + finding.detail
            )
            lines.append(
                f"  {finding.metric:22s} {spec.kind.value:4s} "
                f"backup={backup:15s} {verdict}"
            )
            for assumption in spec.assumptions:
                lines.append(
                    f"    - {assumption.text} "
                    f"(breaks if: {assumption.falsifier})"
                )
        if self.flagged:
            lines.append(
                "  FLAGGED: " + ", ".join(self.flagged) + " — do not quote "
                "or gate on flagged metrics until each is resolved "
                "(a soft metric with no independent hard backup stays "
                "flagged by design)"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """JSON-serialisable form for reports: findings plus the full
        audited specs, so assumption texts travel with the report."""
        return {
            "metrics": {
                name: spec.to_dict()
                for name, spec in sorted(self.ledger.items())
                if any(f.metric == name for f in self.findings)
            },
            "findings": [f.to_dict() for f in self.findings],
            "all_ok": self.all_ok,
            "flagged": self.flagged,
        }


def _normalized_spec(name: str, spec: object) -> MetricSpec:
    """Re-validate one ledger entry and return a proper MetricSpec.

    The audit accepts only ``MetricSpec`` values (anything else
    raises TypeError, mirroring ``audit_ledger``) and coerces the
    kind: a spec built by bypassing ``__post_init__`` with a plain
    ``"soft"`` string is audited as SOFT, and a garbage kind raises
    ValueError instead of auditing clean. The spec is rebuilt through
    ``dataclasses.replace`` — which re-runs ``__post_init__`` — when
    the kind differs, when the assumptions are not a tuple, or when
    any assumption item is not a ``MetricAssumption``: a bypass-built
    spec with junk assumption items raises TypeError here, loudly,
    instead of auditing clean and crashing at render time. A
    non-string ``hard_backup`` raises TypeError the same way: the
    summary renders the backup with a string format, so a
    bypass-built int backup would flag cleanly and then crash the
    render, and a list backup would raise unhashable inside the
    audit itself. A
    well-typed but misconfigured spec (a HARD metric carrying a
    backup) is NOT rebuilt, so the audit flags it
    ``FLAGGED_BAD_BACKUP`` instead of raising: flagging is the
    audit's job for configuration defects, raising is for malformed
    values. The audit stores the re-validated specs, so the summary
    can never crash on a hand-built kind, a hand-built assumption
    item, or a hand-built backup.
    """
    if not isinstance(spec, MetricSpec):
        raise TypeError(
            f"ledger entry {name!r} is not a MetricSpec: "
            f"got {type(spec).__name__}"
        )
    try:
        kind = MetricKind(spec.kind)
    except (ValueError, TypeError):
        raise ValueError(
            f"metric {name!r}: field 'kind' must be 'hard' or "
            f"'soft', got {spec.kind!r}"
        ) from None
    backup = spec.hard_backup
    if backup is not None and not isinstance(backup, str):
        raise TypeError(
            f"metric {name!r}: field 'hard_backup' must be a "
            f"string or None, got {type(backup).__name__}"
        )
    assumptions = spec.assumptions
    items_ok = isinstance(assumptions, tuple) and all(
        isinstance(item, MetricAssumption) for item in assumptions
    )
    if kind is not spec.kind or not items_ok:
        return _dataclass_replace(spec, kind=kind)
    return spec


def _audit_entry(
    name: str,
    spec: MetricSpec,
    ledger: Mapping[str, MetricSpec],
    measured: frozenset[str] | None = None,
) -> LedgerFinding:
    """The audit verdict for one entry of a ledger.

    ``measured`` is the set of metric names this report actually
    measured. A soft metric whose backup was not measured in this
    report is flagged FLAGGED_NO_BACKUP: naming a backup in the
    registry is not proof it exists in the report. When ``measured``
    is None the audited set itself counts as measured (whole-ledger
    audits and the names-only wrapper). The spec is re-validated
    here too, so a direct caller gets the same fail-closed behavior
    as the audit entry points: a non-``MetricSpec`` raises
    TypeError, a garbage kind raises ValueError, and a plain-string
    kind is coerced before the softness decision is made.
    """
    spec = _normalized_spec(name, spec)
    if spec.name != name:
        return LedgerFinding(
            metric=name,
            status=LedgerStatus.FLAGGED_MISFILED,
            detail=f"spec filed under {name!r} is named {spec.name!r}",
        )
    if not spec.assumptions:
        return LedgerFinding(
            metric=name,
            status=LedgerStatus.FLAGGED_NO_ASSUMPTIONS,
            detail="assumption-free metrics are not accepted",
        )
    if spec.kind is MetricKind.SOFT:
        backup = spec.hard_backup
        if not backup:
            return LedgerFinding(
                metric=name,
                status=LedgerStatus.FLAGGED_NO_BACKUP,
                detail="soft metric without hard backup: no independent "
                "hard measurement exists for it — do not quote it as "
                "verified",
            )
        if backup not in ledger:
            return LedgerFinding(
                metric=name,
                status=LedgerStatus.FLAGGED_BAD_BACKUP,
                detail=f"hard backup {backup!r} is not in the ledger",
            )
        backup_spec = _normalized_spec(backup, ledger[backup])
        if backup_spec.kind is not MetricKind.HARD:
            return LedgerFinding(
                metric=name,
                status=LedgerStatus.FLAGGED_BAD_BACKUP,
                detail=f"hard backup {backup!r} is not HARD",
            )
        if measured is not None and backup not in measured:
            return LedgerFinding(
                metric=name,
                status=LedgerStatus.FLAGGED_NO_BACKUP,
                detail=f"hard backup {backup!r} was not measured in "
                "this report",
            )
        return LedgerFinding(
            metric=name,
            status=LedgerStatus.OK,
            detail=f"backed by hard metric {backup!r}",
        )
    if spec.hard_backup is not None:
        return LedgerFinding(
            metric=name,
            status=LedgerStatus.FLAGGED_BAD_BACKUP,
            detail=f"hard metric carries a backup {spec.hard_backup!r}",
        )
    return LedgerFinding(
        metric=name,
        status=LedgerStatus.OK,
        detail="hard metric: directly measured",
    )


def audit_ledger(
    ledger: Mapping[str, MetricSpec] = METRIC_LEDGER,
) -> LedgerAudit:
    """Audit a whole ledger: every metric lists assumptions; every soft
    metric names a hard backup that exists in the ledger and IS hard,
    or is filed unbacked and flagged. Construction already refuses
    assumption-free specs, so the audit re-verifies defensively: a
    hand-built mapping cannot slip a bad entry past it. A value that
    is not a MetricSpec raises TypeError — the audit fails closed,
    never silently passes a malformed entry. The audit stores the
    re-validated specs, so the summary renders real ``MetricKind``
    values even for hand-built entries. Note the shipped ledger
    is NOT all-clean by design: ``calibration_gap`` and
    ``perturbation_stability`` are filed unbacked on purpose (no
    independent backup exists) and are flagged here, exactly as they
    are flagged in the reports that print them.
    """
    findings: list[LedgerFinding] = []
    # Normalize the whole ledger first: a soft metric's backup may
    # sort after it, and the backup-kind check must see it.
    normalized: dict[str, MetricSpec] = {
        name: _normalized_spec(name, ledger[name]) for name in sorted(ledger)
    }
    for name in sorted(normalized):
        findings.append(_audit_entry(name, normalized[name], normalized))
    return LedgerAudit(findings=tuple(findings), ledger=normalized)


def audit_measured(
    measured: Mapping[str, bool],
    ledger: Mapping[str, MetricSpec] = METRIC_LEDGER,
) -> LedgerAudit:
    """Audit exactly the metrics one report measured, derived from the
    live report object at the print site.

    ``measured`` maps metric name -> whether this report measured it;
    names with a False value were not printed and are not audited, so
    the headline never certifies a number the report never showed. A
    soft metric whose backup was not measured in this report is
    flagged FLAGGED_NO_BACKUP. A printed metric with no ledger entry
    is flagged FLAGGED_NOT_IN_LEDGER, never silently clean. A bare
    string is refused (TypeError): auditing its characters would be a
    latent footgun, not a report. A ledger value that is not a
    MetricSpec raises TypeError, and a hand-built spec with a
    non-Enum kind is coerced (garbage kind raises ValueError) —
    the audit fails closed, never silently passes a malformed entry,
    and the audit stores the re-validated specs.
    """
    if isinstance(measured, (str, bytes)) or not isinstance(measured, Mapping):
        raise TypeError(
            "audit_measured needs a mapping of metric name -> measured, "
            f"got {type(measured).__name__}"
        )
    names = frozenset(name for name, was in measured.items() if was)
    # Normalize the measured entries and the backups they name, so
    # the backup-kind check and the summary both see real MetricKind
    # values. Entries the report did not measure are never touched.
    normalized: dict[str, MetricSpec] = {}
    for name in sorted(names):
        spec = ledger.get(name)
        if spec is not None:
            normalized[name] = _normalized_spec(name, spec)
    for name in sorted(names):
        spec = ledger.get(name)
        if (
            isinstance(spec, MetricSpec)
            and isinstance(spec.hard_backup, str)
            and spec.hard_backup in ledger
            and spec.hard_backup not in normalized
        ):
            normalized[spec.hard_backup] = _normalized_spec(
                spec.hard_backup, ledger[spec.hard_backup]
            )
    findings: list[LedgerFinding] = []
    for name in sorted(names):
        spec = normalized.get(name)
        if spec is None:
            findings.append(
                LedgerFinding(
                    metric=name,
                    status=LedgerStatus.FLAGGED_NOT_IN_LEDGER,
                    detail="reported metric has no ledger entry",
                )
            )
        else:
            findings.append(
                _audit_entry(name, spec, normalized, measured=names)
            )
    return LedgerAudit(findings=tuple(findings), ledger=normalized)


def audit_report(
    metric_names: Iterable[str],
    ledger: Mapping[str, MetricSpec] = METRIC_LEDGER,
) -> LedgerAudit:
    """Audit exactly the metrics one report prints, by name.

    Names-only wrapper over :func:`audit_measured` for callers that
    already know every named metric was measured in the report. A
    printed metric with no ledger entry is flagged
    FLAGGED_NOT_IN_LEDGER, never silently clean. A bare string is
    refused (TypeError): ``audit_report("pass_rate")`` would otherwise
    audit its characters.
    """
    if isinstance(metric_names, (str, bytes)):
        raise TypeError(
            "audit_report needs an iterable of metric names, not a "
            "bare string"
        )
    return audit_measured(
        {name: True for name in sorted(set(metric_names))}, ledger=ledger
    )


def require_ledger_ok(audit: LedgerAudit) -> None:
    """Raise on a flagged ledger audit, naming the flagged metrics.
    Callers that gate on the ledger use this; report printers use
    :meth:`LedgerAudit.summary` and let the reader see the flag. An
    empty audit passes: it audited nothing, so there is nothing to
    gate on — a command whose legitimate output measures no metric
    (tiered gate phase, a too-small calibration file) must not fail
    a strict gate that names zero flagged metrics."""
    if audit.flagged:
        raise ValueError(
            "metric ledger has flagged metrics: " + ", ".join(audit.flagged)
        )


def _require_str(value: object, field_name: str, metric: str) -> str:
    """One non-empty, non-blank string field from an untrusted mapping."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"metric {metric!r}: field {field_name!r} must be a non-empty, "
            "non-blank string"
        )
    return value.strip()


def _as_assumptions(value: object, metric: str) -> tuple[MetricAssumption, ...]:
    """Parse the assumptions list of one metric spec, fail-closed."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(
            f"metric {metric!r}: field 'assumptions' must be a list of "
            "mappings"
        )
    if not value:
        raise ValueError(
            f"metric {metric!r}: field 'assumptions' must be a non-empty list"
        )
    parsed: list[MetricAssumption] = []
    seen: set[tuple[str, str]] = set()
    for item in value:
        if not isinstance(item, dict):
            raise TypeError(
                f"metric {metric!r}: each assumption must be a mapping"
            )
        unknown = sorted(set(item) - {"text", "falsifier"})
        if unknown:
            raise ValueError(
                f"metric {metric!r}: assumption has unknown keys: {unknown}"
            )
        assumption = MetricAssumption(
            text=_require_str(item.get("text"), "text", metric),
            falsifier=_require_str(item.get("falsifier"), "falsifier", metric),
        )
        key = (assumption.text, assumption.falsifier)
        if key in seen:
            raise ValueError(
                f"metric {metric!r}: duplicate assumption {key[0]!r}"
            )
        seen.add(key)
        parsed.append(assumption)
    return tuple(parsed)


def spec_from_dict(payload: Mapping[str, object]) -> MetricSpec:
    """Parse one metric spec from an untrusted mapping, fail-closed.

    Missing assumptions, a hard metric with a backup, a non-string
    field, and unknown keys are all refused here — the same rules
    :class:`MetricSpec` enforces at construction. A soft metric
    without a backup is accepted and flagged by the audit, never
    refused: the issue requires flagging. Wrong-typed inputs raise
    TypeError; invalid values raise ValueError.
    """
    if not isinstance(payload, dict):
        raise TypeError("a metric spec must be a mapping")
    known = {"name", "kind", "phenomenon", "assumptions", "hard_backup"}
    unknown = sorted(set(payload) - known)
    if unknown:
        raise ValueError(f"metric spec has unknown keys: {unknown}")
    name = _require_str(payload.get("name"), "name", "<unknown>")
    kind_raw = _require_str(payload.get("kind"), "kind", name)
    if kind_raw not in ("hard", "soft"):
        raise ValueError(
            f"metric {name!r}: field 'kind' must be 'hard' or 'soft', "
            f"got {kind_raw!r}"
        )
    kind = MetricKind(kind_raw)
    phenomenon = _require_str(payload.get("phenomenon"), "phenomenon", name)
    assumptions = _as_assumptions(payload.get("assumptions"), name)
    backup_raw = payload.get("hard_backup")
    if backup_raw is not None and (
        not isinstance(backup_raw, str) or not backup_raw.strip()
    ):
        raise ValueError(
            f"metric {name!r}: field 'hard_backup' must be a non-empty, "
            "non-blank string or absent"
        )
    backup = backup_raw.strip() if isinstance(backup_raw, str) else None
    return MetricSpec(
        name=name,
        kind=kind,
        phenomenon=phenomenon,
        assumptions=assumptions,
        hard_backup=backup,
    )


def ledger_from_dicts(
    payloads: Sequence[Mapping[str, object]],
) -> Mapping[str, MetricSpec]:
    """Build a ledger from untrusted spec mappings, fail-closed.

    Duplicate names are refused. After parsing, every SOFT spec that
    names a backup must resolve it to a HARD metric in the same ledger
    — a soft metric whose backup is missing or soft is refused at
    build time, not just flagged at audit. A soft spec with no backup
    is accepted and flagged by the audit (the honest unbacked filing).
    """
    specs = [spec_from_dict(payload) for payload in payloads]
    ledger: dict[str, MetricSpec] = {}
    for spec in specs:
        if spec.name in ledger:
            raise ValueError(f"duplicate metric {spec.name!r} in ledger")
        ledger[spec.name] = spec
    for spec in specs:
        if spec.kind is MetricKind.SOFT:
            backup = spec.hard_backup
            if backup is None:
                continue
            if backup not in ledger:
                raise ValueError(
                    f"soft metric {spec.name!r}: hard backup {backup!r} "
                    "is not in the ledger"
                )
            if ledger[backup].kind is not MetricKind.HARD:
                raise ValueError(
                    f"soft metric {spec.name!r}: hard backup {backup!r} "
                    "is not HARD"
                )
    return MappingProxyType(ledger)
