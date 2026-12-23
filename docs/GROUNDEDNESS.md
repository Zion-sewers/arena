# Groundedness triangle (arena#66)

Retrieval is a control stage, not a lookup. Grade it separately from
generation, or the model gets blamed for index, ranking, and freshness
regressions and prompt edits get used to patch index problems.

Groundedness is three axes, each with its own signals and remediation.
This eval reports one verdict per axis and has no collapsed
groundedness score field to quote instead: collapsing the triangle is
the defect it exists to catch.

## What runs

`agenteval-bench groundedness --case examples/groundedness-case.json`

Recorded cases in, per-axis verdicts out. No retriever and no
generator run here, so the gate is reproducible in CI. Exit codes:
0 PASS, 1 FAIL, 2 UNMEASURED or bad input.

## Axes

| Axis | Measures | Fails when |
| --- | --- | --- |
| coverage | required docs found in the retrieved ranking; missing coverage on critical slices; rank instability across repeated retrieval runs | coverage below policy floor (critical slices tolerate no missing coverage), or instability above ceiling |
| faithfulness | claims supported by retrieved evidence | supported share below floor; a claim whose supporting doc was not retrieved is unsupported even if true from memory |
| citation | citations point at retrieved supporting evidence | uncited claim, citation of an unretrieved doc, or citation of a retrieved non-supporting doc, each named separately |

An absent signal (no required docs, no claims, no repeated runs) is
UNMEASURED with exit code 2, never a vacuous PASS.

## Stage attribution (hold-fixed protocol)

For a failing case, record two paired experiments:

- hold retrieved context fixed, vary the prompt: tests whether
  generation obeys the evidence gate;
- hold the prompt fixed, vary retrieved context: tests whether
  retrieval supplies the right evidence.

Pairs that do not actually hold the named factor fixed are refused at
construction. Whichever experiment repairs every baseline-failing axis
owns the failure: `retrieval-attributed`, `generation-attributed`,
`both` (each repair alone suffices), or `neither` (neither suffices).
A failing case with no recorded pair is `unmeasured`, never guessed.
On a labeled battery, `attribution_accuracy` measures agreement with
the injected fault and gates against policy
`min_attribution_accuracy`.

## Freshness routing

Sources carry update-frequency metadata (`fast` / `slow`) per slice. A
coverage failure, or a coverage regression versus recorded
`baseline_cases`, on a fast-changing slice routes to
`retrieval-debug`, never to `prompt-edit`: a prompt edit cannot
retrieve a doc that is not there. The routing function enforces this
for every attribution value.

## Policy defaults

`min_coverage`, `min_faithfulness`, `min_citation`, and
`min_attribution_accuracy` default to 1.0; `max_rank_instability`
defaults to 0.0; `critical_slices` defaults to empty. Relax them in
the case JSON `policy` object, explicitly, per suite.

Evidence tags: coverage/faithfulness/citation metrics are established
in RAG eval literature; hold-fixed stage attribution as a hard routing
rule is an adaptation. Neutral travel/warehouse domains only.

## Recorded JSON schema

Top level: `name`, `cases`, optional `sources`, `pairs`,
`baseline_cases`, `expected_attribution` (map of case id to
attribution label), and `policy`. A pair is
`{"baseline": case, "prompt_varied": case, "context_varied": case}`;
the baseline must equal the suite case it attributes, claim ids and
`supporting_doc_ids` must be identical across arms (only
`cited_doc_ids` may move), and the prompt arm must hold retrieved ids
and repeated runs fixed. `baseline_cases` are earlier recordings of
the same case ids with the same slice and required set; regression is
computed over the matched population only. All sources in one slice
must agree on `update_frequency`. A labeled attribution that
disagrees with the computed attribution fails the report verdict and
the CLI exit code, as does a fast-slice coverage regression. Coverage
without recorded repeated runs is UNMEASURED, not stable.

Attribution credit is restricted to labeled cases that are failing
and paired; labels on healthy or unpaired cases, and `unmeasured` as
a label, are refused. A repair arm must leave every axis PASS:
trading one axis failure for another is not a repair, and an arm with
an UNMEASURED axis makes attribution UNMEASURED. Rank instability
combines set churn with Kendall tau rank distance, so a reversed
ranking is unstable. Note the asymmetry: with retrieved context held
fixed, the prompt arm can move citation only; coverage and
faithfulness are functions of the retrieved set, so a faithfulness
failure attributes to retrieval or neither, never to generation.
