# Stage-substitution honesty

A pipeline score is only an end-to-end measurement when every stage
actually ran. When a stage is substituted with ground truth, an
oracle, or a stub, every score at or downstream of that stage
measures the remaining stages in isolation. The classic case:
simulated OCR fed dataset-provided text reports a healthy downstream
NER score, while the real OCR stage scores near zero. The simulated
run isolates NER behavior. It says nothing about automation success.

## Rules

1. **Declaration is mandatory.** The run manifest lists every
   pipeline stage, in order, as `executed` or `substituted`. A
   missing declaration fails at authoring time; it never defaults
   to executed. A substituted stage must name precisely what
   replaced it ("OCR substituted with dataset-provided text", not
   "clean run") and declare the substitution kind:
   `ground_truth`, `oracle`, or `stub`. An executed stage carrying
   a substitution description is a contradiction and fails too.
2. **No end-to-end claims from isolated runs.** A run with any
   substituted stage is a stage-isolated run. The report generator
   (`generate_report`) rejects `end_to_end` claims from it; only
   `stage_isolated` claims are valid. Scores at or downstream of a
   substituted stage carry a `stage_isolated` flag naming the
   substituted stages that isolate them. Scores strictly upstream
   of every substitution keep their flag clear.
3. **No silent re-promotion.** Release-gate evidence validation
   (`check_release_gate`) rejects stage-isolated scores whose stage
   is on the critical path. Stages are critical by default; the
   gate may declare its own critical path, and unknown stage names
   in it fail closed. Empty or unknown evidence is never allowed.

## Usage

```bash
agenteval-bench stage-substitution --case examples/stage-substitution-case.json
PYTHONPATH=src python -m agenteval_bench.stage_substitution_demo
```

Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input. A run with no scores
or no claims is UNKNOWN, never a vacuous pass. The headline metric
is `stage_substitution_executed_rate`: executed stages per declared
stage. It measures declaration coverage of the pipeline, not
quality; a rate below 1.0 means every downstream score must be read
as stage-isolated.

## Limits

This validates declarations, not reality. It cannot detect a stage
that was substituted but declared executed; that needs run
instrumentation. What it removes is the honest-but-sloppy path
where a declared substitution still produces an end-to-end headline
or release evidence.
