# Pre-deployment dispatch simulation

Before a multi-actor fleet takes production traffic, answer one
question cheaply: will the dispatcher starve some actors and overload
others before the first production call? (arena#76)

Evidence level: adaptation. Expert-assignment simulation with k-means
at k = planned expert count is an established MoE data-readiness
technique; applying it to agent-fleet dispatch is the adaptation.

## Mechanism

1. Take a representative sample of production-like tasks. Embed each
   task with at least two embedding models and record the vectors as
   named views in the sample file. Views are inputs; this tool does
   not call an embedding model.
2. Cluster each view with k = planned actor count (deterministic
   k-means: farthest-point first restart, seeded k-means++ after,
   lowest inertia wins).
3. Inspect the cluster-size distribution per view. The report carries
   the distribution, the concentration index (normalized Herfindahl
   index of cluster shares, 0 = perfectly even, 1 = one actor takes
   all), the top-ceiling share, and any starved clusters.
4. Gate readiness on it. Deployment is blocked when the top quartile
   of actors (the largest ceil(actors/4) clusters) would take more
   than the threshold share of tasks, default 50%: the top quartile
   holding a majority of all work is concentration at any actor
   count. A cluster below half its fair share (1/(2*actors)),
   including an empty cluster, also blocks: that actor starves.
   Remediate by rebalancing the sample, splitting hot actors, or
   changing the actor count, before production traffic.

A single embedding view is refused, and two views that are identical
after row normalization are refused as one view with two names.
Embedding separability depends on the embedding model, so disagreement
between views is reported in the report, never silently resolved:
readiness requires every view to pass.

## Use

Sample format:

```json
{"tasks": [{"id": "task-001",
            "views": {"embed-a": [0.1, 0.2], "embed-b": [0.3, 0.4, 0.5]}}]}
```

```bash
agenteval-bench dispatch-simulate --actors 8 --sample examples/dispatch-sample.json
agenteval-bench dispatch-simulate --actors 8 --sample sample.json --threshold 0.5 --out report.json
PYTHONPATH=src python -m agenteval_bench.dispatch_simulation_demo
```

Exit codes: 0 `READY`, 1 `BLOCKED`, 2 bad input.

## Recording in a benchmark snapshot

The report is release evidence. Record it in the immutable benchmark
snapshot (arena#38) at publish time; the snapshot journal binds the
manifest bytes, so editing the recorded report after publish is
detected at load:

```bash
agenteval-bench snapshot publish --suite suite.yaml --store store \
  --version v1 --owner platform --why "release" \
  --release-evidence report.json
agenteval-bench snapshot show --store store --suite <name> --version v1
```

A dispatch report entering release evidence is re-derived from its own
recorded distributions before it is recorded: a hand-edited verdict
cannot be published as readiness.

## Honest limits

The simulation is only as representative as the sample, and cluster
assignment is a proxy for the real dispatcher, not the dispatcher
itself. A READY verdict says the task geometry does not obviously
concentrate at this actor count in these embedding views. It does not
prove production load will balance.
