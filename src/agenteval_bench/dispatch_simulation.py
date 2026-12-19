"""Pre-deployment dispatch simulation (arena#76).

Before a multi-actor fleet takes production traffic, cluster a
representative task sample with k = planned actor count and inspect
the assignment distribution. If the top quartile of actors would take
a majority of tasks, or some actor would starve below half its fair
share, deployment is not ready: rebalance, split hot actors, or change
the actor count before launch, not after the first incident.

Evidence level: adaptation. Expert-assignment simulation with k-means
at k = planned expert count is an established MoE data-readiness
technique; applying it to agent-fleet dispatch is the adaptation.

Embedding views are inputs, not computed here: the sample carries at
least two precomputed embedding views per task (for example two
embedding models over the same task text). A single view is refused,
and two views that are exact copies of each other (after row
normalization, when dimensions match) are refused as one view wearing
two names. Disagreement between views is reported in the report and
never silently resolved: readiness requires every view to pass.

Gate defaults, documented choices:
* top-ceiling share = share of tasks held by the largest
  ceil(actors / 4) clusters (the top quartile of actors). Default
  threshold 0.50: the top quartile holding a majority of all work is
  concentration, whatever the actor count. Configurable per run.
* starvation floor = half the fair share, 1 / (2 * actors). A cluster
  below it (including empty) blocks readiness.
* concentration index = normalized Herfindahl index of cluster
  shares, (HHI - 1/k) / (1 - 1/k), in [0, 1]: 0 is perfectly even,
  1 is every task on one actor. Reported per view; the gate itself
  reads top-ceiling share and starvation, both named in reasons.

Clustering is deterministic k-means (Lloyd iterations): restart 0 uses
farthest-point initialization, further restarts use seeded k-means++;
the lowest-inertia result wins, so a report is reproducible from
(sample, actors, threshold, seed, restarts). Empty clusters are kept
and reported, never reseeded away: an empty cluster is the starvation
signal this simulation exists to surface.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

Verdict = Literal["READY", "BLOCKED"]

DEFAULT_THRESHOLD = 0.50
DEFAULT_SEED = 42
DEFAULT_RESTARTS = 4
MAX_ITERATIONS = 100
DISAGREEMENT_SPREAD = 0.15
REPORT_KIND = "dispatch-simulation"


class DispatchInputError(ValueError):
    """The sample or policy cannot support a simulation. Fail closed."""


@dataclass(frozen=True)
class DispatchPolicy:
    actors: int
    threshold: float = DEFAULT_THRESHOLD
    seed: int = DEFAULT_SEED
    restarts: int = DEFAULT_RESTARTS

    def __post_init__(self) -> None:
        if isinstance(self.actors, bool) or self.actors < 2:
            raise DispatchInputError(
                f"actors must be an integer >= 2, got {self.actors!r}"
            )
        if not math.isfinite(self.threshold) or not 0.0 < self.threshold <= 1.0:
            raise DispatchInputError(
                f"threshold must be in (0, 1], got {self.threshold!r}"
            )
        if isinstance(self.restarts, bool) or self.restarts < 1:
            raise DispatchInputError(
                f"restarts must be an integer >= 1, got {self.restarts!r}"
            )

    @property
    def top_ceiling_count(self) -> int:
        return math.ceil(self.actors / 4)

    @property
    def starvation_floor(self) -> float:
        return 1.0 / (2 * self.actors)


@dataclass(frozen=True)
class EmbeddingView:
    name: str
    vectors: tuple[tuple[float, ...], ...]

    @property
    def dimension(self) -> int:
        return len(self.vectors[0]) if self.vectors else 0


@dataclass(frozen=True)
class DispatchSample:
    task_ids: tuple[str, ...]
    views: tuple[EmbeddingView, ...]


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_sample(data: object) -> DispatchSample:
    """Validate an untrusted sample document into typed form.

    Shape: {"tasks": [{"id": str, "views": {view_name: [float, ...]}}]}.
    Every task must carry the same set of at least two views; each view
    has one consistent dimension across tasks; all values finite.
    """
    if not isinstance(data, dict):
        raise DispatchInputError("sample must be a JSON object with a 'tasks' list")
    tasks = data.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise DispatchInputError("sample 'tasks' must be a non-empty list")
    task_ids: list[str] = []
    seen_ids: set[str] = set()
    view_names: tuple[str, ...] | None = None
    columns: dict[str, list[tuple[float, ...]]] = {}
    dimensions: dict[str, int] = {}
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise DispatchInputError(f"tasks[{index}] must be an object")
        task_id = task.get("id")
        if not isinstance(task_id, str) or not task_id:
            raise DispatchInputError(f"tasks[{index}] needs a non-empty string 'id'")
        if task_id in seen_ids:
            raise DispatchInputError(f"duplicate task id {task_id!r}")
        seen_ids.add(task_id)
        task_ids.append(task_id)
        views = task.get("views")
        if not isinstance(views, dict):
            raise DispatchInputError(f"task {task_id!r} needs a 'views' object")
        names = tuple(sorted(views))
        if view_names is None:
            if len(names) < 2:
                raise DispatchInputError(
                    "sample needs at least 2 embedding views per task; "
                    f"got {len(names)} ({', '.join(names) or 'none'}). "
                    "A single embedding view is one signal, not a gate."
                )
            view_names = names
            columns = {name: [] for name in names}
        elif names != view_names:
            raise DispatchInputError(
                f"task {task_id!r} views {names} do not match the sample "
                f"view set {view_names}; every task needs every view"
            )
        for name in names:
            raw = views[name]
            if not isinstance(raw, list) or not raw:
                raise DispatchInputError(
                    f"task {task_id!r} view {name!r} must be a non-empty list of numbers"
                )
            if not all(_is_number(v) and math.isfinite(float(v)) for v in raw):
                raise DispatchInputError(
                    f"task {task_id!r} view {name!r} contains a non-finite "
                    "or non-numeric value"
                )
            vector = tuple(float(v) for v in raw)
            if name in dimensions and dimensions[name] != len(vector):
                raise DispatchInputError(
                    f"view {name!r} dimension drifts: task {task_id!r} has "
                    f"{len(vector)}, earlier tasks have {dimensions[name]}"
                )
            dimensions[name] = len(vector)
            columns[name].append(vector)
    assert view_names is not None
    views_tuple = tuple(
        EmbeddingView(name=name, vectors=tuple(columns[name])) for name in view_names
    )
    _refuse_duplicate_views(views_tuple)
    return DispatchSample(task_ids=tuple(task_ids), views=views_tuple)


def _normalized_rows(view: EmbeddingView) -> tuple[tuple[float, ...], ...] | None:
    rows: list[tuple[float, ...]] = []
    for vector in view.vectors:
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            return None
        rows.append(tuple(round(v / norm, 9) for v in vector))
    return tuple(rows)


def _refuse_duplicate_views(views: tuple[EmbeddingView, ...]) -> None:
    """Two names over identical geometry are one view, not two."""
    normalized: dict[str, tuple[tuple[float, ...], ...] | None] = {
        view.name: _normalized_rows(view) for view in views
    }
    for i, left in enumerate(views):
        for right in views[i + 1 :]:
            if left.dimension != right.dimension:
                continue
            a, b = normalized[left.name], normalized[right.name]
            if a is not None and a == b:
                raise DispatchInputError(
                    f"embedding views {left.name!r} and {right.name!r} are "
                    "identical after row normalization; that is one view "
                    "with two names, not two independent views"
                )


def _sq_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum((x - y) * (x - y) for x, y in zip(a, b, strict=True))


def _farthest_point_init(
    vectors: tuple[tuple[float, ...], ...], k: int
) -> list[tuple[float, ...]]:
    dim = len(vectors[0])
    mean = tuple(sum(v[d] for v in vectors) / len(vectors) for d in range(dim))
    first = max(range(len(vectors)), key=lambda i: _sq_distance(vectors[i], mean))
    centers = [vectors[first]]
    while len(centers) < k:
        nxt = max(
            range(len(vectors)),
            key=lambda i: min(_sq_distance(vectors[i], c) for c in centers),
        )
        centers.append(vectors[nxt])
    return centers


def _kmeanspp_init(
    vectors: tuple[tuple[float, ...], ...], k: int, rng: random.Random
) -> list[tuple[float, ...]]:
    centers = [vectors[rng.randrange(len(vectors))]]
    while len(centers) < k:
        weights = [
            min(_sq_distance(v, c) for c in centers) for v in vectors
        ]
        total = sum(weights)
        if total <= 0.0:
            centers.append(vectors[rng.randrange(len(vectors))])
            continue
        pick = rng.random() * total
        cumulative = 0.0
        chosen = len(vectors) - 1
        for i, weight in enumerate(weights):
            cumulative += weight
            if pick <= cumulative:
                chosen = i
                break
        centers.append(vectors[chosen])
    return centers


def _lloyd(
    vectors: tuple[tuple[float, ...], ...],
    centers: list[tuple[float, ...]],
) -> tuple[list[int], float]:
    k = len(centers)
    dim = len(vectors[0])
    assignments = [-1] * len(vectors)
    for _ in range(MAX_ITERATIONS):
        changed = False
        for i, vector in enumerate(vectors):
            best = min(range(k), key=lambda c: _sq_distance(vector, centers[c]))
            if assignments[i] != best:
                assignments[i] = best
                changed = True
        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for vector, cluster in zip(vectors, assignments, strict=True):
            counts[cluster] += 1
            for d in range(dim):
                sums[cluster][d] += vector[d]
        centers = [
            tuple(sums[c][d] / counts[c] for d in range(dim))
            if counts[c]
            else centers[c]
            for c in range(k)
        ]
        if not changed:
            break
    inertia = sum(
        _sq_distance(vector, centers[cluster])
        for vector, cluster in zip(vectors, assignments, strict=True)
    )
    return assignments, inertia


def cluster_sizes(
    view: EmbeddingView, policy: DispatchPolicy
) -> tuple[tuple[int, ...], float]:
    """Deterministic k-means cluster sizes for one view, best restart."""
    vectors = view.vectors
    best_sizes: tuple[int, ...] | None = None
    best_inertia = math.inf
    for restart in range(policy.restarts):
        if restart == 0:
            centers = _farthest_point_init(vectors, policy.actors)
        else:
            rng = random.Random(policy.seed * 100003 + restart)
            centers = _kmeanspp_init(vectors, policy.actors, rng)
        assignments, inertia = _lloyd(vectors, centers)
        if inertia < best_inertia:
            best_inertia = inertia
            sizes = [0] * policy.actors
            for cluster in assignments:
                sizes[cluster] += 1
            best_sizes = tuple(sizes)
    assert best_sizes is not None
    return best_sizes, best_inertia


@dataclass(frozen=True)
class ViewReport:
    name: str
    dimension: int
    cluster_sizes: tuple[int, ...]
    concentration_index: float
    top_ceiling_share: float
    max_share: float
    starved_clusters: tuple[int, ...]
    inertia: float
    verdict: Verdict
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "dimension": self.dimension,
            "cluster_sizes": list(self.cluster_sizes),
            "distribution_desc": sorted(self.cluster_sizes, reverse=True),
            "concentration_index": self.concentration_index,
            "top_ceiling_share": self.top_ceiling_share,
            "max_share": self.max_share,
            "starved_clusters": list(self.starved_clusters),
            "inertia": self.inertia,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class DispatchReport:
    actors: int
    sample_size: int
    threshold: float
    top_ceiling_count: int
    starvation_floor: float
    seed: int
    restarts: int
    views: tuple[ViewReport, ...]
    disagreement: bool
    disagreement_detail: str
    verdict: Verdict
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": REPORT_KIND,
            "actors": self.actors,
            "sample_size": self.sample_size,
            "threshold": self.threshold,
            "top_ceiling_count": self.top_ceiling_count,
            "starvation_floor": self.starvation_floor,
            "seed": self.seed,
            "restarts": self.restarts,
            "views": [view.to_dict() for view in self.views],
            "disagreement": self.disagreement,
            "disagreement_detail": self.disagreement_detail,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
        }


def simulate(sample: DispatchSample, policy: DispatchPolicy) -> DispatchReport:
    n = len(sample.task_ids)
    if n < policy.actors:
        raise DispatchInputError(
            f"sample has {n} tasks for {policy.actors} actors; "
            "k-means at k = actor count needs at least one task per actor"
        )
    view_reports: list[ViewReport] = []
    for view in sample.views:
        sizes, inertia = cluster_sizes(view, policy)
        shares = tuple(size / n for size in sizes)
        hhi = sum(share * share for share in shares)
        concentration = (hhi - 1.0 / policy.actors) / (1.0 - 1.0 / policy.actors)
        top_share = sum(sorted(shares, reverse=True)[: policy.top_ceiling_count])
        starved = tuple(
            i for i, share in enumerate(shares) if share < policy.starvation_floor
        )
        reasons: list[str] = []
        if top_share > policy.threshold:
            reasons.append(
                f"view {view.name!r}: top {policy.top_ceiling_count} of "
                f"{policy.actors} actors would take {top_share:.1%} of tasks, "
                f"above the {policy.threshold:.1%} concentration threshold"
            )
        if starved:
            reasons.append(
                f"view {view.name!r}: cluster(s) {list(starved)} below the "
                f"starvation floor {policy.starvation_floor:.1%} of tasks "
                f"(sizes {[sizes[i] for i in starved]} of {n})"
            )
        view_reports.append(
            ViewReport(
                name=view.name,
                dimension=view.dimension,
                cluster_sizes=sizes,
                concentration_index=concentration,
                top_ceiling_share=top_share,
                max_share=max(shares),
                starved_clusters=starved,
                inertia=inertia,
                verdict="BLOCKED" if reasons else "READY",
                reasons=tuple(reasons),
            )
        )
    verdicts = {view.verdict for view in view_reports}
    spread = max(v.top_ceiling_share for v in view_reports) - min(
        v.top_ceiling_share for v in view_reports
    )
    disagreement = len(verdicts) > 1 or spread > DISAGREEMENT_SPREAD
    if len(verdicts) > 1:
        detail = (
            "views disagree on readiness: "
            + ", ".join(f"{v.name}={v.verdict}" for v in view_reports)
            + "; reported, not resolved: readiness requires every view to pass"
        )
    elif spread > DISAGREEMENT_SPREAD:
        detail = (
            f"views agree on verdict but top-ceiling share spreads "
            f"{spread:.1%} across views (above {DISAGREEMENT_SPREAD:.0%}); "
            "embedding separability is view-dependent, treat the margin "
            "as uncertain"
        )
    else:
        detail = "views agree on verdict and concentration within tolerance"
    reasons = tuple(reason for view in view_reports for reason in view.reasons)
    return DispatchReport(
        actors=policy.actors,
        sample_size=n,
        threshold=policy.threshold,
        top_ceiling_count=policy.top_ceiling_count,
        starvation_floor=policy.starvation_floor,
        seed=policy.seed,
        restarts=policy.restarts,
        views=tuple(view_reports),
        disagreement=disagreement,
        disagreement_detail=detail,
        verdict="BLOCKED" if reasons else "READY",
        reasons=reasons,
    )


def validate_dispatch_report(data: object) -> dict[str, object]:
    """Validate a recorded report before it enters a snapshot manifest.

    Release evidence must be the report this module produced, not an
    arbitrary JSON object with the right kind string: the gate fields
    are re-derived from the recorded per-view distributions and must
    agree with the recorded verdict.
    """
    if not isinstance(data, dict):
        raise DispatchInputError("dispatch report must be a JSON object")
    if data.get("kind") != REPORT_KIND:
        raise DispatchInputError(f"dispatch report kind must be {REPORT_KIND!r}")
    actors = data.get("actors")
    sample_size = data.get("sample_size")
    threshold = data.get("threshold")
    if not isinstance(actors, int) or isinstance(actors, bool) or actors < 2:
        raise DispatchInputError("dispatch report 'actors' must be an integer >= 2")
    if (
        not isinstance(sample_size, int)
        or isinstance(sample_size, bool)
        or sample_size < actors
    ):
        raise DispatchInputError(
            "dispatch report 'sample_size' must be an integer >= actors"
        )
    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not 0.0 < float(threshold) <= 1.0
    ):
        raise DispatchInputError("dispatch report 'threshold' must be in (0, 1]")
    views = data.get("views")
    if not isinstance(views, list) or len(views) < 2:
        raise DispatchInputError("dispatch report needs at least 2 view reports")
    policy = DispatchPolicy(actors=actors, threshold=float(threshold))
    expected_blocked = False
    for view in views:
        if not isinstance(view, dict):
            raise DispatchInputError("each dispatch view report must be an object")
        sizes = view.get("cluster_sizes")
        if (
            not isinstance(sizes, list)
            or len(sizes) != actors
            or not all(
                isinstance(s, int) and not isinstance(s, bool) and s >= 0
                for s in sizes
            )
            or sum(sizes) != sample_size
        ):
            raise DispatchInputError(
                "view cluster_sizes must be actor-count non-negative "
                "integers summing to sample_size"
            )
        shares = [s / sample_size for s in sizes]
        top_share = sum(sorted(shares, reverse=True)[: policy.top_ceiling_count])
        recorded_top = view.get("top_ceiling_share")
        if (
            not isinstance(recorded_top, (int, float))
            or isinstance(recorded_top, bool)
            or abs(float(recorded_top) - top_share) > 1e-9
        ):
            raise DispatchInputError(
                "view top_ceiling_share does not match its cluster_sizes"
            )
        blocked = top_share > policy.threshold or any(
            share < policy.starvation_floor for share in shares
        )
        if view.get("verdict") != ("BLOCKED" if blocked else "READY"):
            raise DispatchInputError(
                "view verdict does not match the gate re-derived from "
                "its cluster_sizes"
            )
        expected_blocked = expected_blocked or blocked
    if data.get("verdict") != ("BLOCKED" if expected_blocked else "READY"):
        raise DispatchInputError(
            "report verdict does not match the gate re-derived from its views"
        )
    return data
