# Groundedness triangle (arena#66)

Retrieval is a control stage in the pipeline, not a lookup. Evaluate
it separately from generation, or the model gets blamed for index,
ranking, and freshness regressions and prompt edits get used to patch
index problems.

## Three axes, never one score

- **Coverage**: was the relevant knowledge retrieved at all?
  Required doc ids present in the retrieved set, misses named.
- **Faithfulness**: are the answer's claims supported by retrieved
  evidence? A claim counts only when a declared supporting doc was
  actually retrieved, not merely present in the corpus.
- **Citation-correctness**: do citations point at the correct
  evidence? Every cited doc must support the claim and have been
  retrieved; an uncited claim is incorrect, never vacuously correct.

The axes fail independently: right docs ignored (coverage pass,
faithfulness fail), faithful to the wrong evidence (faithfulness
pass on the retrieved subset, coverage fail), supported claim citing
the wrong doc (faithfulness pass, citation fail). One collapsed
score hides which stage to fix, so the report type carries no
aggregate field and `collapse_axes` refuses. Empty ground truth is
UNMEASURED, never a vacuous pass.

Each case may declare per-axis expected verdicts; mismatches are
named per axis.

## Hold-fixed disentanglement

`attribute_failure` runs the 2x2 paired experiments for a failing
case with a generator callable `(prompt_id, retrieved_ids) -> claims`:

- hold retrieved context fixed, vary the prompt: tests whether
  generation obeys the evidence gate;
- hold the prompt fixed, vary retrieved context to the oracle set
  (required docs first, distractors kept): tests whether retrieval
  supplies the right evidence.

Verdict: `retrieval-attributed`, `generation-attributed`, `both`
(each single move fixes, or only both together fix), or `neither`
(baseline already passes, or even both moves fail; escalate instead
of guessing). The verdict routes the fix to the owning stage.

## Slice-aware freshness

Sources carry update-frequency metadata (`fast` / `slow` / `static`)
with a freshness budget per frequency. A coverage failure or a
coverage regression against a recorded baseline on a fast-changing
slice with a stale required source routes to retrieval debugging and
forbids prompt editing for that case, whatever the attribution says.
A stale index is never patched by editing the prompt.

## Battery

`groundedness_demo` runs travel and warehouse corpora with
controlled retrieval perturbations and injected faults (retrieval,
generation, joint, ungroundable). Attribution must match the
injected label on every labeled case; unlabeled or missing cases
are mismatches, never silently dropped.

## Honesty boundary

Support is declared ground truth (`supporting_doc_ids` per claim),
not inferred entailment. The module measures the three axes against
declared support labels; whoever labels support owns that judgment.

## CLI

```bash
agenteval-bench groundedness --cases examples/groundedness-cases.json
```

Exit 0 = all axes pass on every case and expectations match,
1 = an axis fails or an expectation mismatches,
2 = an axis is UNMEASURED or the input is unusable.
The three axis rates are filed in the metric ledger as
`groundedness_coverage`, `groundedness_faithfulness`, and
`groundedness_citation_correctness`.

## Recorded-case routing and the case schema

With `--sources`, the CLI also routes each failing recorded case:
coverage failure alone to retrieval debugging, faithfulness or
citation failure with coverage passing to prompt editing, both
sides to both stages, and the stale fast-slice hard rule overrides
everything (`prompt_edit_allowed=false`). This is axis-derived
routing from a recording; causal attribution needs the live
generator protocol below.

Case JSON schema: a list of objects with `case_id`, `slice`,
`required_doc_ids` (ground-truth doc ids), `retrieved`
(`[{"doc_id": ..., "rank": 1}]`, ranks unique), `claims`
(`[{"claim_id": ..., "supporting_doc_ids": [...],
"cited_doc_ids": [...]}]`), and optional `expected`
(`{"coverage": "pass|fail|unmeasured", "faithfulness": ...,
"citation_correctness": ...}`). Sources JSON: a list of
`{"doc_id", "slice", "update_frequency": "fast|slow|static",
"age_days"}`. A failing worked example ships as
`examples/groundedness-failing-cases.json` with
`examples/groundedness-sources.json`; it exits 1 and routes to
retrieval debugging with prompt editing forbidden.

## Library protocol (hold-fixed attribution)

```python
from agenteval_bench.groundedness import (
    Claim, GroundednessCase, RetrievedDoc, attribute_failure, route_fix,
)

case = GroundednessCase(
    case_id="travel-1", slice_name="travel",
    required_doc_ids=("refund-policy",),
    retrieved=(RetrievedDoc("baggage-policy", 1),),
    claims=(),
)

def generate(prompt_id, retrieved_ids):
    # Call your system with this prompt variant and retrieved set;
    # return its claims with declared supporting and cited doc ids.
    return (Claim("refund-window", ("refund-policy",), ("refund-policy",)),)

report = attribute_failure(
    case, generate, baseline_prompt="v1", variant_prompt="v2",
)
print(report.attribution)  # retrieval-attributed here
```

Coverage is set membership over required docs; rank is recorded
for diagnosis but ranking quality inside the retrieved set is not
scored. Labeling `supporting_doc_ids` per claim is the adoption
cost: someone who knows the corpus declares support once per case,
and every axis then measures mechanically against that declaration.
