# Proxy-validity suite (arena#70)

Every verifier sensor (transcription check, silence detector, MOS
predictor, forced aligner, any proxy) is tested against human-labeled
failure cases, and its false-pass rate is reported: how often the
sensor says PASS on a case a human labeled FAIL. A candidate sensor
(for example a forced aligner, VERSA, or SpeechMOS style predictor) is
a candidate, never proof, until that measurement exists.

## Why not agreement

`validity.py` grades proxy agreement with ground truth. Agreement is
symmetric, and the dangerous direction is asymmetric. A sensor on 950
human-pass cases and 50 human-failure cases that passes everything
agrees 95% of the time and false-passes 100% of failures. The suite in
`src/agenteval_bench/proxy_validity.py` grades the rates a gate
actually depends on:

- false-pass rate, overall and per failure mode. An aggregate can hide
  one collapsed mode behind many clean ones, so each mode is measured
  and bounded separately.
- abstain-on-failure rate. Abstaining on every failure gives a
  false-pass rate of zero and detects nothing.
- false-fail rate. Failing everything also gives a false-pass rate of
  zero and gates nothing usefully.

Every comparison uses the Wilson 95% interval UPPER bound, never the
point estimate. Zero false passes in 5 failure cases is a point
estimate of 0.0 with an upper bound near 0.43.

## Statuses

| Status | Meaning | May gate |
| --- | --- | --- |
| `gateable` | Measured on enough human-labeled cases, every bound cleared | yes |
| `not_gateable` | Measured, and a bound was exceeded | no |
| `unknown` | False-pass rate not measured well enough to judge | no |

Unknown covers too few human-labeled failure cases, an unmeasured
failure mode, too few human-labeled pass cases, and labels that are
not human (synthetic and model labels are excluded and counted, never
treated as ground truth). A sensor with an unknown false-pass rate
cannot gate a verdict: `sensor_may_gate` is False and
`require_sensor_may_gate` raises `SensorNotGateableError` with the
recorded reasons.

Precedence: when a sensor gates a verdict, this false-pass gate
governs. The agreement grade in `docs/VALIDITY.md` is reporting-only;
a sensor can be a validated proxy by agreement and still be refused
here, and the refusal wins at the gate.

Trust boundary: counts, labels, and sensor kind are caller-asserted
records. This suite enforces consistency and a canonical policy
floor; annotator identity, dataset version, and sensor version are
the caller's audit responsibility, and the serialized report carries
the policy, phenomenon, measures, and blind spots for that audit.

## Perceptual proxies

MOS predictors and similar proxies are never accepted as replacements
for human perceptual labels. `may_replace_human_labels` is False for
every sensor, gateable or not: gating a verdict under a recorded
policy is not becoming the human label. A perceptual proxy must also
declare its blind spots (for example emphasis, warmth, breathiness)
before it can be evaluated at all.

## Policy defaults

`ProxyValidityPolicy` defaults are policy choices, recorded in every
report: false-pass Wilson upper bound at most 0.10 overall and per
failure mode, abstain-on-failure upper bound at most 0.20, false-fail
upper bound at most 0.20, at least 35 human-labeled failure cases (the
smallest clean run whose upper bound clears 0.10), at least 20
human-labeled pass cases, and at least 10 failure cases in every
observed failure mode before that mode counts as measured.

## Use

```python
from agenteval_bench.proxy_validity import (
    HumanLabel, LabeledCase, SensorKind, SensorReading, SensorSpec,
    SensorVerdict, evaluate_suite, render_suite_summary,
    require_sensor_may_gate,
)

suite = evaluate_suite(specs, cases, readings_by_sensor)
print(render_suite_summary(suite))
require_sensor_may_gate(suite.reports[0])  # raises unless gateable
```

Readings must cover every declared sensor and every case exactly once:
a sensor tested on a cherry-picked subset has an unknown rate on the
rest. The report record recomputes its status from its counts at
construction, so a hand-built GATEABLE claim without the measurement
behind it is refused before it can reach the gate.

Demo: `PYTHONPATH=src python -m agenteval_bench.proxy_validity_demo`
(silence detector refuted on clipped phonemes, transcription check
gateable, MOS predictor unknown and refused, agreement trap refuted).

## Evidence level

Adaptation: the suite pattern (per-sensor false-pass measurement,
unknown cannot gate, perceptual proxies never replace human labels) is
implemented from the issue mechanism. Candidate sensors named in the
source remain unverified, and no real sensor is measured by this
module until a caller supplies human labels and recorded readings.
