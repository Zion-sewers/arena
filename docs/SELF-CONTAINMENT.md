# Retrieval-unit self-containment pre-gate (arena#97)

A retrieval unit that only makes sense next to its source document
corrupts every score computed over it: coverage and
citation-correctness over "The CEO called the acquisition a turning
point" measure retrieval luck against unanswerable references, and a
model that answers from such a unit is rewarded for hallucinating
the missing referents. This gate runs at corpus-build time, before
scoring: units that are not interpretable in isolation are rejected
or flagged there, not scored around at eval time. It is the
garbage-in protection for the groundedness axes, complementary to
span-level boundary-error checks.

Adaptation of *GraphRAG: The Definitive Guide* ch. 10 extraction
guidelines: descriptions used as standalone retrieval units must be
atomic and self-contained, with full entity names and no pronoun or
bare definite description standing in for a named entity.

## The strict rule

Token-based and deterministic; no pattern matching on content.
Sentence by sentence:

- A pronoun (`it`, `they`, `this`, `he`, `we`, `you`, ...) needs a
  named antecedent earlier in the same sentence. An antecedent in a
  previous sentence does not rescue it: "Microsoft reported record
  revenue. It also announced layoffs" fails, by design. Restate the
  name or merge the sentences.
- A bare definite description (`the` plus a role, organization, or
  event noun such as `the CEO`, `the company`, `the acquisition`,
  allowing up to six intervening modifiers of any case, as in
  `the very large software company` or `the U.S. CEO`, stopped by
  clause-boundary words) needs a named entity somewhere in the
  same sentence. Demonstrative determiners count too (`that
  company`), and sentence-initial demonstrative `that` before a
  verb ("That was a turning point.", "That changed everything.")
  counts as a pronoun. Contractions keep their pronoun (`they'll`
  is `they`), and a numeric modifier does not hide the noun (`the
  2024 CEO`).
- A named entity is a capitalized name token that is not
  sentence-initial, a sentence-initial name corroborated by a
  capitalized non-initial use elsewhere in the unit or by a
  following capitalized token, a mixed-case name token (McDonald,
  iPhone), or a caller-declared entity matched as an exact token
  sequence.

Verdicts are three-state. PASS is assessed with no violation. FAIL
carries at least one located violation; an empty unit fails.
UNKNOWN means not assessable: no alphabetic text, or mostly
non-Latin script, because the lexicons are English. Admission
(`partition_admissible`) admits only PASS units; FAIL and UNKNOWN
are both rejected, with per-unit reasons.

## Running it

```bash
agenteval-bench self-containment --case examples/self-containment-case.json
PYTHONPATH=src python -m agenteval_bench.self_containment_demo
```

The case file is `{"units": [{"unit_id", "text",
"declared_entities"?}, ...]}` with strict keys and duplicate-key
refusal. The CLI exits 0 when every unit passes, 1 on FAIL or
UNKNOWN, 2 on bad input. `--json` and `--out` follow the other
battery commands, and the payload lists admitted and rejected unit
ids. The pass rate and unknown rate are registered in the metric
ledger with their assumptions.

## Limits

English only. All-caps acronyms (NASA, IBM) are not treated as
named entities unless declared, because capitalization alone cannot
tell NASA from CEO; `declared_entities` is the supported path, and
a declaration cannot launder a bare description ("the company" or
"big company" as a declared entity is refused; a bare noun inside a
declaration needs a name-like token beside it, as in "Microsoft
company"). Relative pronouns (which, who, and non-initial that)
are not flagged. A capitalized common noun mid-sentence can be
mistaken for a name, and title-case-everything text switches
case-based name detection off (declared entities still count),
because capitalization there carries no information. The gate checks
referential self-containment only: not truth, relevance,
completeness, or whether a named entity is the right one.
