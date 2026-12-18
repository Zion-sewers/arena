# Conversational failure signals (issue #60)

Source: Chip Huyen, *AI Engineering* ch.10, monitoring and user feedback
(established). Implicit feedback is easy to give in a chat interface and
hard to extract. This module extracts it as typed events and feeds it into
the eval pipeline, so monitoring signals become gate inputs.

## Signals and their eval mapping

| Signal | Eval metric | Gate input | Checking | Triggers gate |
|---|---|---|---|---|
| early-termination | stop_generation_rate | early_termination_rate | exhaustive | yes |
| error-correction | correction_rate | error_correction_rate | exhaustive | yes |
| rephrase | rephrase_rate | rephrase_rate | spot | no |
| action-correction | action_correction_rate | action_correction_rate | spot | no |
| distrust-query | distrust_query_rate | citation_coverage_input | spot | no |
| user-edit | edit_rate | preference_pair_count | exhaustive | yes |
| complaint (clustered) | complaint_rate_by_cluster | complaint_cluster_counts | spot | no |

Policy rule, enforced in code: a signal that can trigger a gate must be
checked exhaustively. Spot checking is only for sampled-review signals.
Distrust queries never trigger a correctness gate: "are you sure?" signals
missing detail or general distrust, not necessarily wrongness.

## Guarantees

- Every event carries conversation id, turn index, and segment keys
  (user, release, prompt/chain version, time bucket). Events without
  provenance cannot be constructed.
- User edits become preference pairs (query, losing=original,
  winning=edited) for judge calibration. An empty edit is a parse error,
  and `audit_extraction` recounts edits in against pairs out; a dropped
  edit fails the audit by name.
- Metrics break down by user, release, prompt/chain version, and time.
  Missing segment values are flagged as incomplete dimensions instead of
  being pooled into a global number.
- Detectors are deterministic hand-coded rules anchored to turn starts
  and user role. A learned model plugs in through the `classifier` seam
  of `extract_signals`; it cannot invent user edits, which come from data.

## Use

```bash
agenteval-bench signals --conversations examples/conversations.json
PYTHONPATH=src python -m agenteval_bench.conversational_signals_demo
```

Input is a JSON list of conversations with typed turns; see
`examples/conversations.json`. Complementary to tracebench (issue #41),
which mines structured traces rather than conversational feedback.
