# Embedding structure battery (arena#93)

Recall@K answers one question: did the declared relevant items rank
in the top K for the declared queries. Two structural corruptions
pass that test while poisoning everything downstream:

- Geometric: hub vectors that sit near everything and intrude into
  most neighbor lists, a collapsed anisotropic space where every
  vector points one way, and neighborhoods that dissolve under
  small noise. In high dimensions nearest neighbors are fragile;
  mass concentrates and random vectors are near-orthogonal, so a
  shared component quietly becomes a hub.
- Relation: an embedding is a structure-preserving map, and its
  failures are the relations it drops. Paraphrase should stay near
  its anchor, negation should move far, and an analogy
  `a:b :: c:d` should preserve direction (`b - a + c` near `d`).
  A model where paraphrase and negation sit at the same distance
  from the anchor has dropped the relation.

## What runs

`agenteval_bench.embedding_structure.run_battery` takes two or more
embedding models over the same item ids and the same relation and
analogy probes, so no model passes by being measured on easier
probes than its peer. Each model gets two axis verdicts, reported
separately. There is no blended headline score, because one number
is exactly how one axis hides the other.

Geometric axis:

- Hubness: skewness of the k-NN occurrence counts plus the worst
  hub share of neighbor lists. Defaults flag skewness above 1.5 or
  a hub in more than half of all neighbor lists.
- Noise stability: mean k-NN overlap@k after seeded Gaussian noise
  (sigma relative to vector norm, 3 trials by default).
- Anisotropy: centroid norm of the unit vectors, with mean pairwise
  cosine reported beside it.

Relation axis:

- Paraphrase/negation: worst per-probe margin
  `cos(anchor, paraphrase) - cos(anchor, negation)`. Every probe
  must hold; a mean must not hide a collapsed probe.
- Analogy: worst per-probe margin of the expected item against
  every non-participant candidate for the predicted direction
  `unit(b) - unit(a) + unit(c)`.

Ties in every ranking break by item id, so input order can never
inflate or deflate a score. Malformed input (duplicate ids,
dimension mismatch, zero or non-finite vectors, unknown probe ids,
mismatched probe sets across models) is refused with `ValueError`.
An axis with too little signal (too few items, no probes) is
UNMEASURED, never a vacuous PASS.

## The adversarial claim, executable

`inject_hubness` builds a concrete corrupted model: every vector
gains a shared component and one item becomes that direction, the
classic route to hubness. `collapse_relation` moves every negation
to a near-duplicate of its paraphrase. The demo and tests assert
both corrupted models keep recall@1 at 1.0 over exact-match queries
for every item, while the battery flags the first on the geometric
axis and the second on the relation axis. `recall_at_k` exists as a
diagnostic for exactly this demonstration; it is never part of a
verdict.

Run it:

```bash
PYTHONPATH=src python -m agenteval_bench.embedding_structure_demo
```

## Limits

- Recorded vectors in, verdict out. The battery does not run an
  embedding model, fetch vectors, or judge whether the declared
  probes are the right probes.
- The shipped synthetic sources (`Provenance.SYNTHETIC_SEEDED`) are
  constructed geometry with fixed angles. They prove gate
  mechanics, nothing about any real embedding model. Real models
  enter as recorded vectors with `Provenance.RECORDED`.
- Thresholds are policy defaults, not universal constants. The
  skewness ceiling sits where seeded healthy sources and the
  injected hub separate widely; a real corpus should calibrate
  thresholds against its own healthy snapshot and pass them in
  explicitly through `StructurePolicy`.
- No CLI command yet: the Python API and the demo are the surface.
  A recorded-case JSON loader belongs with a CLI command, not
  before one is needed.
