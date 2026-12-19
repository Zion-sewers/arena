# Causal grounding: evidence-removal ablation as a separate gate axis

Source: arena#77. Perceptual grounding asks whether a claim can be
tied to the correct evidence region. Causal grounding asks whether
the model actually depended on that evidence. A claim can localize
correctly while the answer is computed from priors (localizing the
right invoice region but inferring the tax amount from context), so
the two axes are measured and reported separately, never collapsed
into one score. [adaptation: the battery and gate shape; the
perceptual/causal distinction is the source chapter's]

## The protocol

```
case x {real, blank, random evidence}, prompt identical
  -> total variation distance real-vs-blank and real-vs-random
  -> both must clear the configured min_divergence, else
     evidence_ignored (the answer comes from priors)
counterfactual pair, exactly one factor changed
  -> output must change exactly in the declared fields
  -> missing change = evidence_ignored, extra change = drift
probes: absent elements + present controls
  -> false alarms = prior_override; misses gated at the same
     ceiling so an always-absent responder cannot pass
perceptual: cited region vs expected region, its own axis
```

### 1. Evidence-removal ablation

Each case runs under real evidence, blank evidence, and random
evidence from a different domain. `run_battery` invokes the
caller-supplied runner once per condition with the identical prompt;
only the evidence id changes, so prompt drift between conditions is
impossible by construction. The three evidence ids must be distinct
and the random domain must differ from the real domain, or the
ablation compares a condition against itself and is refused at
validation.

The divergence statistic is total variation distance between the
categorical output-label distributions (0 identical, 1 disjoint).
Both comparisons must clear `min_divergence`: clearing only blank
proves the model reacts to evidence presence, not evidence content,
and fails as evidence-ignored with the weak comparison named.
Thresholds are declared per benchmark config; `GateConfig` has no
defaults, and the recorded JSON must declare all three thresholds.
A condition below `min_samples` (floor 3) is UNMEASURED and voids
the gate; raw divergences are still reported when computable.

### 2. Counterfactual pairs

A pair is two factor maps differing in exactly one factor. Two
changed factors, zero changed factors, or a dropped/added factor
are rejected at validation time: single-factor control is what
makes the output diff attributable. `expected_changed_fields`
declares where the structured output must change. A missing
expected change attributes to evidence-ignored, a change anywhere
else attributes to drift, and both branches can fire on one pair.
Base and counterfactual outputs with different field sets, or an
expected field absent from the output, are UNMEASURED.

### 3. Discriminative probing

Binary present/absent questions. Absent-element false alarms
attribute to prior-override (priors overriding evidence).
Present-element controls are gated at the same
`max_probe_error_rate` ceiling, so a responder that always answers
absent fails on misses instead of passing by degeneracy. A battery
with no absent probes, no present controls, or unanswered probes
is UNMEASURED on the probe axis. The same fail-closed rule applies
to the counterfactual axis: no pairs means unmeasured, not pass.

### Axes and the gate

The report carries per-axis outcomes (perceptual, ablation,
counterfactual, probe), the causal roll-up of the three causal
sub-axes, and the overall outcome: fail if any axis fails, else
unmeasured if any axis is unmeasured, else pass. There is no
collapsed numeric score. A case can pass perceptual grounding and
fail the suite on causal grounding; that combination is the
headline failure this battery exists to catch. Reports are plain
dicts (`to_dict`) with a sha256 fingerprint;
`verify_report_fingerprint` recomputes it. That is tamper-evidence,
not forgery-proof.

Honesty boundary: `run_battery` invokes caller-supplied runner
callables and `evaluate_recorded` grades recorded outputs. The
module makes no network call and runs no model; the model adapter
and recording provenance rest on the operator, the same limit as
every replay surface in this repo. Output labels are exact
categorical strings, so paraphrased-but-equal answers count as
different labels; label canonicalization is the operator's
recording discipline. Divergence over labels is evidence of
dependence, not proof of the internal mechanism, and not answer
correctness: a wrong real-evidence label that moves under ablation
passes this axis, so correctness must be gated elsewhere. The
example case file is a format fixture with the minimum sample
counts, not a recommended operating point; calibrate
`min_divergence`, `min_samples`, and probe counts per benchmark. A runner that
raises or returns malformed output makes that unit UNMEASURED with
the failure type recorded, never a pass and never silently dropped.

## CLI

```
agenteval-bench causal-grounding --case examples/causal-grounding-case.json
agenteval-bench causal-grounding --case case.json --json --out report.json
```

Exit 0 = PASS, 1 = FAIL, 2 = UNMEASURED or bad input. The case file
declares the model, the three config thresholds, cases, recorded
samples per condition, counterfactual pairs and outputs, and
probes with answers. Unknown keys, unknown or duplicate ids, and
undeclared thresholds are refused.
