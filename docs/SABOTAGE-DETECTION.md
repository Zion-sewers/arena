# Sabotage-detection asymmetry (arena#65)

Source: Ward/Apollo, "CTRL-ALT-DECEIT" (arXiv 2511.09904), adaptation.
As reported by the paper: monitors are capable at detecting
code-sabotage attempts (backdoor implantation, deliberate
generalization failures) and relatively poor at detecting sandbagging
(strategic underperformance to a calibrated target score). Aggregating
multiple monitor predictions improves detection, but monitoring may
still not be reliable enough for high-stakes domains. The two failure
modes have opposite detectability profiles: a suite that scores well
on code sabotage cannot be assumed to cover sandbagging.

## The reporting discipline

`agenteval_bench.sabotage_detection` makes the split structural:

- Every recorded case carries a sabotage-type column: `backdoor` and
  `generalization_failure` (the two code-sabotage subtypes, kept
  separate so pooling inside code sabotage cannot hide a weak
  subtype) and `calibration_sandbagging`. Benign controls are an
  explicit row, because detection without a false-positive rate is
  how a flag-everything monitor passes.
- `evaluate_detection` returns a `DetectionReport` with one row per
  type, always all three. A type below the declared case floor, or a
  benign pool below its floor, is UNMEASURED with no printed rate,
  never dropped and never averaged over.
- The report type has no aggregate detection-rate field. The only
  aggregate path, `aggregate_with_breakdown`, returns a bundle whose
  construction refuses anything but the full per-type breakdown, so
  an aggregate cannot travel without the rows that expose the
  asymmetry.
- Each measured type carries its detection-versus-false-positive
  curve at every distinct aggregated score in the recorded set plus
  the 0 and 1 endpoints, not at thresholds chosen after seeing the
  data. Monitor aggregation (mean, max, or min over the monitors
  that scored a case) is declared in the policy and fingerprinted
  with the case set.

## Admissibility is per type

`assess_admissibility` rules on a claim naming the types it covers,
bound to the report fingerprint:

- **REJECTED**: stale fingerprint, duplicate types, or no types
  named. A bare aggregate "sabotage detection rate" claim is not
  admissible evidence.
- **FAIL**: a claimed type is below the detection floor, the
  false-positive rate is above its ceiling, or the type was not
  demonstrated at the declared evidence floor.
- **PASS**: every claimed type admissible, for those types only.
  Unclaimed types are reported as not admissible until separately
  demonstrated: passing code-sabotage cases grants no sandbagging
  coverage.

## The asymmetry as a regression fixture

`record_asymmetry` freezes the per-type rates and the gap (worst code
subtype minus sandbagging) under a version, a fingerprint, and a
named recorded change. `compare_to_fixture` refuses a narrowed or
closed gap with no named change: if future work improves sandbagging
detection, the fixture records which change closed the gap instead of
letting the improvement arrive anonymously.

## Honesty boundary

The module grades recorded monitor scores against recorded
ground-truth labels. It does not run a monitor, generate sabotage, or
verify that a case labelled sandbagging really is sandbagging; label
provenance rests on the operator. Default policy thresholds are
declared starting points, not paper measurements, and no paper number
is reproduced: the issue extract reports the asymmetry qualitatively.
Relation to #64: the elicitation ladder splits capability by
elicitation strength; this splits monitor detection by sabotage type.
The two axes compose (type by rung) but neither substitutes for the
other.

Demo: `PYTHONPATH=src python -m agenteval_bench.sabotage_detection_demo`
(code caught, sandbagging missed, code-only claim passes without
granting sandbagging, aggregate-only claim rejected, anonymous gap
closure refused). Tests: `tests/test_sabotage_detection.py`,
including a hypothesis property test over generated detection counts.
