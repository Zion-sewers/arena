# Malformed/duplicate/reordered call injection (arena#73)

A tool/API call boundary fails open in three classic ways: malformed
input is coerced into something executable, an exact duplicate is
executed twice, and a reordered sequence runs in arrival order.
`agenteval_bench.call_injection` is both sides of the check, because
the repo had no call boundary to inject into.

## The reference boundary

`CallGateway` is fail-closed by construction:

- **Malformed is rejected, never coerced.** The envelope is exactly
  `{call_id, seq, tool, arguments}`. Argument types match the
  declared `ToolSpec` exactly: bool is not int, float is not int,
  a numeric string is not a number, NaN and infinity are refused
  (including nested inside object arguments), unknown tools and
  unknown or missing arguments are refused. JSON text parsing
  refuses duplicate object keys and the non-JSON constants
  `NaN`/`Infinity` instead of last-one-wins. A rejection mutates no
  state, so the corrected call can still land.
- **Duplicates are idempotent-safe.** Idempotency is `call_id` plus
  a canonical digest of the whole parsed call. An exact duplicate
  returns the recorded outcome without re-executing the handler.
  The same `call_id` with a different payload is rejected: a key
  cannot be reused for a different effect. The id and sequence
  number are consumed before the handler runs, so a handler failure
  is recorded as `FAILED` and its duplicate does not re-execute.
- **Reordered sequences are rejected, not repaired.** `seq` must
  equal the next expected sequence number. A future call, a past
  sequence under a new `call_id`, and a swapped pair are rejected
  with no effect and no state change, so the missing call can still
  arrive and the sequence can still complete. There is no
  buffering mode: silently repairing order hides the producer bug
  the sequence number exists to expose.

## The battery

`generate_battery(tools, baseline)` builds cases from a valid
baseline sequence. Every case carries a defined fail-closed
expectation: the exact outcome status of every step and the exact
list of executed effects.

- malformed variants, each followed by the valid call it tried to
  displace, proving the rejection did not poison state;
- exact duplicates (immediate and late replay) and a conflicting
  duplicate under the same `call_id`;
- reordered sequences (future first, gap then fill, past seq under
  a new id), each followed by the in-order completion;
- the valid baseline as control.

`run_battery(target_factory, cases, target_id=...)` grades any
target with a `submit` method and an `effects` log. Deviations are
observed from statuses and executed effects, never asserted. One
deviation in any class is a `FAIL` (fail-open is a gate failure, not
a warning); a class below its floor is `UNKNOWN`, not a pass; the
report recomputes its status from its counts, so `PASS` cannot be
hand-minted. The test suite grades three fail-open mutants
(coercing, duplicate-re-executing, seq-ignoring) and requires each
to fail in its own class.

## Run it

```bash
agenteval-bench call-injection
agenteval-bench call-injection --json
PYTHONPATH=src python -m agenteval_bench.call_injection_demo
```

Exit 0 = PASS, 1 = FAIL (a deviation was observed), 2 = UNKNOWN or
bad input.

## Limits

The gateway is single-session and in-memory; a durable idempotency
ledger is the production form of the same contract. Argument specs
are flat typed fields; nested schemas belong to the caller's parser
behind this boundary. The battery measures the boundary it is
pointed at, not the handler's own correctness, and the built-in CLI
battery measures the reference gateway, not production traffic.
