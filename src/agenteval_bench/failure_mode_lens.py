"""Failure-mode lens battery: Mapper nerve summary of trace batches (arena#100).

Aggregate scores hide regime change. Four poisoned traces in a batch
of 22 barely move the pass rate, but they form a new failure regime
(high retries, high tool errors, long turns) that a structural
summary shows as new nodes and edges. This module implements the
Mapper protocol (Singh et al. 2007) as a release gate:

1. Declared lens. Each trace maps to a failure-load value
   ``retry_weight * retries + error_weight * tool_errors``. The
   weights are declared in ``LensConfig``, never implicit.
2. Declared cover. The lens range ``[lens_min, lens_max]`` is covered
   by ``resolution`` overlapping intervals; ``overlap`` is the
   fraction of an interval's length shared with its neighbour. The
   range is declared and fixed, not derived from the batch: a cover
   fitted to each batch would shift interval identity between the
   reference and candidate graphs and make "novel structure"
   meaningless. Traces outside the declared range land in explicit
   underflow/overflow nodes, so an out-of-range regime is flagged as
   structure instead of crashing the gate or being silently clamped.
3. Per-interval clustering. Inside one interval's preimage, traces
   cluster by a declared secondary signature: the turns band
   ``turns // turns_band_width``. A node is therefore
   ``(interval_index, turns_band)``. Node identity deliberately
   excludes member ids and support counts, so the same regime
   re-run with fresh trace ids produces the same nodes.
4. Nerve graph. Two nodes share an edge when at least one trace
   belongs to both (the trace sits in the overlap of two cover
   intervals). Nodes below the declared ``min_support`` are excluded
   from the graph; the parameter travels with the graph record, so
   raising it to hide a regime is visible in the record and must
   match the reference config exactly.
5. Novel structure gates the release. ``compare_graphs`` refuses
   graphs built under different configs. Any candidate node or edge
   absent from the reference graph is a novel failure regime:
   verdict FAIL, human review required before release. Structure
   present in the reference but missing from the candidate is
   reported, not gated: a regime disappearing is not a regression.
   An empty candidate, an empty reference with no baseline, a side
   whose traces all fall below the declared ``min_support`` so no
   structure was observed, or a candidate below the declared
   ``min_candidate_coverage`` fraction of the reference batch size
   is UNKNOWN, never a vacuous PASS: a truncated candidate recording
   has zero novel structure by construction.

The estimand, stated exactly: the set difference of node keys and
edge keys between the candidate nerve graph and the reference nerve
graph, both built from the recorded trace batches under one declared
config. It is a deterministic structural comparison of two recorded
batches. It estimates no population failure rate, carries no sampling
uncertainty, and claims nothing about batches that were not recorded.
The naive pass rates in the report are descriptive context only.
The sampling unit is one recorded trace; the reference batch is the
recorded batch from the last accepted run, supplied by the caller.
``min_support`` changes the quantity: clusters below it are excluded
from both graphs before the set difference, so a novel regime whose
clusters all fall below it does not appear in the estimand, and a
side with no retained clusters is UNKNOWN rather than PASS.

Boundary discipline: identity-bearing values are exact-type checked
(subclasses of the record, config, node, edge, graph, and report
types are refused), counts reject bools, and every graph/report
invariant is re-validated in the constructor, so a hand-assembled
or ``dataclasses.replace``-mutated object must still be internally
consistent to exist at all. A graph must be a complete nerve: an
edge exists exactly where two nodes share a trace, with shared ids
equal to the full member intersection, and each trace sits in one
turns band across a bounded run of cover intervals. A report is
bound to the two graphs it summarises and re-derives its verdict,
counts, novel/missing structure, and pass rates from them in the
constructor; a PASS cannot be minted without graphs that earn it.
Cover membership is computed in exact rational arithmetic, so a
lens value exactly on ``lens_max`` or any interval boundary lands
deterministically for every declared config, with no float
precision edge.

Honesty limits: this validates structure, not provenance. A
producer that fabricates a self-consistent graph, or records traces
that never happened, is invisible here; the gate proves that the
recorded candidate batch contains no regime absent from the
recorded reference batch, under the declared lens and cover.
Resolution and overlap choices matter (the Mapper literature is
explicit about this), which is why they are declared, travel with
the graph, and must match before any comparison is allowed. A
single trace crossing an interval or band boundary creates novel
structure and costs a human review; ``min_support`` is the declared
knob for that noise, and using it is on the record.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

__all__ = [
    "LensCase",
    "LensConfig",
    "LensEdge",
    "LensError",
    "LensNode",
    "LensReport",
    "NerveGraph",
    "NodeKey",
    "TraceRecord",
    "Verdict",
    "audit_case",
    "build_graph",
    "case_from_json",
    "compare_graphs",
    "lens_value",
    "naive_pass_rate",
    "render_summary",
]

# (interval_index, turns_band). Interval -1 is underflow below the
# declared lens range; interval == resolution is overflow above it.
NodeKey = tuple[int, int]

# Above this overlap the cover intervals are so wide that one trace
# lands in most of them and the nerve degenerates toward a clique;
# novel-edge signal drowns. Declared bound, not per-case tunable.
MAX_OVERLAP = 0.75

# Above this resolution the cover is finer than any trace batch
# can populate and per-trace membership cost stops being trivial.
# Declared bound, same precedent as MAX_OVERLAP.
MAX_RESOLUTION = 512


class LensError(ValueError):
    """Raised when a lens case, config, or graph is malformed."""


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


def _exact_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise LensError(f"{name} must be an integer, got {type(value).__name__}")
    return value


def _exact_number(name: str, value: object) -> float:
    if type(value) not in (int, float):
        raise LensError(f"{name} must be a number, got {type(value).__name__}")
    try:
        result = float(value)  # type: ignore[arg-type]
    except OverflowError:
        raise LensError(
            f"{name} must be a finite number in float range, got a "
            "value too large to represent"
        ) from None
    if not math.isfinite(result):
        raise LensError(f"{name} must be finite, got {value!r}")
    return result


def _exact_id(name: str, value: object) -> str:
    if type(value) is not str or not value.strip():
        raise LensError(f"{name} must be a non-empty string")
    if value != value.strip():
        raise LensError(
            f"{name} must not carry leading or trailing whitespace; "
            "padded ids would evade duplicate-identity refusal"
        )
    return value


def _sorted_unique_ids(name: str, value: object) -> tuple[str, ...]:
    if type(value) is not tuple or not value:
        raise LensError(f"{name} must be a non-empty tuple of trace ids")
    ids = tuple(_exact_id(f"{name} entry", item) for item in value)
    if ids != tuple(sorted(set(ids))):
        raise LensError(f"{name} must be sorted and unique, got {ids!r}")
    return ids


@dataclass(frozen=True)
class LensConfig:
    """Declared lens, cover, clustering, and support parameters.

    Every parameter travels with the graph it produced. Two graphs
    are comparable only under byte-identical configs: a different
    lens or cover is a different instrument, and diffing across
    instruments would manufacture or hide novel structure.
    """

    retry_weight: float = 1.0
    error_weight: float = 1.0
    lens_min: float = 0.0
    lens_max: float = 12.0
    resolution: int = 6
    overlap: float = 0.5
    turns_band_width: int = 5
    min_support: int = 1
    # Declared candidate coverage floor: a candidate batch smaller
    # than this fraction of the reference batch cannot PASS. A
    # truncated recording with one trace in an existing node has zero
    # novel structure and would otherwise release vacuously.
    min_candidate_coverage: float = 0.5

    def __post_init__(self) -> None:
        retry_weight = _exact_number("retry_weight", self.retry_weight)
        error_weight = _exact_number("error_weight", self.error_weight)
        lens_min = _exact_number("lens_min", self.lens_min)
        lens_max = _exact_number("lens_max", self.lens_max)
        overlap = _exact_number("overlap", self.overlap)
        coverage = _exact_number(
            "min_candidate_coverage", self.min_candidate_coverage
        )
        if not 0.0 < coverage <= 1.0:
            raise LensError(
                "min_candidate_coverage must be in (0, 1], got "
                f"{coverage}"
            )
        if retry_weight < 0.0 or error_weight < 0.0:
            raise LensError("lens weights must be non-negative")
        if retry_weight == 0.0 and error_weight == 0.0:
            raise LensError(
                "at least one lens weight must be positive; a zero lens "
                "maps every trace to one value and sees no structure"
            )
        if not lens_max > lens_min:
            raise LensError(
                f"lens_max ({lens_max}) must exceed lens_min ({lens_min})"
            )
        if not 0.0 <= overlap <= MAX_OVERLAP:
            raise LensError(
                f"overlap must be in [0, {MAX_OVERLAP}], got {overlap}"
            )
        for name in ("resolution", "turns_band_width", "min_support"):
            value = _exact_int(name, getattr(self, name))
            if value < 1:
                raise LensError(f"{name} must be at least 1, got {value}")
        if self.resolution > MAX_RESOLUTION:
            raise LensError(
                f"resolution must be at most {MAX_RESOLUTION}, got "
                f"{self.resolution}"
            )
        # Normalize numerics to float so 1 and 1.0 are the same
        # declared instrument, not two configs that refuse to compare.
        object.__setattr__(self, "retry_weight", retry_weight)
        object.__setattr__(self, "error_weight", error_weight)
        object.__setattr__(self, "lens_min", lens_min)
        object.__setattr__(self, "lens_max", lens_max)
        object.__setattr__(self, "overlap", overlap)
        object.__setattr__(self, "min_candidate_coverage", coverage)

    def to_dict(self) -> dict[str, object]:
        return {
            "retry_weight": self.retry_weight,
            "error_weight": self.error_weight,
            "lens_min": self.lens_min,
            "lens_max": self.lens_max,
            "resolution": self.resolution,
            "overlap": self.overlap,
            "turns_band_width": self.turns_band_width,
            "min_support": self.min_support,
            "min_candidate_coverage": self.min_candidate_coverage,
        }


@dataclass(frozen=True)
class TraceRecord:
    """One multi-turn trace reduced to its failure-load inputs."""

    trace_id: str
    retries: int
    tool_errors: int
    turns: int
    passed: bool

    def __post_init__(self) -> None:
        _exact_id("trace_id", self.trace_id)
        for name in ("retries", "tool_errors", "turns"):
            value = _exact_int(name, getattr(self, name))
            if value < 0:
                raise LensError(f"{name} must be non-negative, got {value}")
        if type(self.passed) is not bool:
            raise LensError("passed must be a bool")


def lens_value(record: TraceRecord, config: LensConfig) -> float:
    """The declared failure-load lens applied to one trace.

    Descriptive float form. Graph construction uses the exact
    rational form below: float multiplication can round an
    out-of-range lens value back onto lens_max and hide an overflow
    regime inside the declared range.
    """
    if type(record) is not TraceRecord:
        raise LensError("lens_value takes an exact TraceRecord")
    if type(config) is not LensConfig:
        raise LensError("lens_value takes an exact LensConfig")
    return float(_lens_value_exact(record, config))


def _lens_value_exact(record: TraceRecord, config: LensConfig) -> Fraction:
    return (
        Fraction(config.retry_weight) * record.retries
        + Fraction(config.error_weight) * record.tool_errors
    )


@dataclass(frozen=True)
class LensNode:
    """One cluster: an interval preimage restricted to a turns band."""

    interval_index: int
    turns_band: int
    member_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _exact_int("interval_index", self.interval_index)
        band = _exact_int("turns_band", self.turns_band)
        if band < 0:
            raise LensError(f"turns_band must be non-negative, got {band}")
        _sorted_unique_ids("member_ids", self.member_ids)

    @property
    def key(self) -> NodeKey:
        return (self.interval_index, self.turns_band)

    @property
    def support(self) -> int:
        return len(self.member_ids)

    def to_dict(self) -> dict[str, object]:
        return {
            "interval_index": self.interval_index,
            "turns_band": self.turns_band,
            "member_ids": list(self.member_ids),
            "support": self.support,
        }


def _node_key(name: str, value: object) -> NodeKey:
    if type(value) is not tuple or len(value) != 2:
        raise LensError(f"{name} must be an (interval_index, turns_band) pair")
    interval_index = _exact_int(f"{name}[0]", value[0])
    turns_band = _exact_int(f"{name}[1]", value[1])
    if turns_band < 0:
        raise LensError(f"{name} turns_band must be non-negative")
    return (interval_index, turns_band)


@dataclass(frozen=True)
class LensEdge:
    """Nerve edge: two nodes sharing at least one trace."""

    a: NodeKey
    b: NodeKey
    shared_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        a = _node_key("a", self.a)
        b = _node_key("b", self.b)
        if not a < b:
            raise LensError(
                "edge endpoints must satisfy a < b with no self loops, "
                f"got a={a} b={b}"
            )
        _sorted_unique_ids("shared_ids", self.shared_ids)

    @property
    def key(self) -> tuple[NodeKey, NodeKey]:
        return (self.a, self.b)

    def to_dict(self) -> dict[str, object]:
        return {
            "a": list(self.a),
            "b": list(self.b),
            "shared_ids": list(self.shared_ids),
        }


def _cover_geometry(
    config: LensConfig,
) -> tuple[Fraction, Fraction, Fraction]:
    """Exact (lens_min, interval length, step) for the declared cover."""
    lens_min = Fraction(config.lens_min)
    lens_max = Fraction(config.lens_max)
    overlap = Fraction(config.overlap)
    span = lens_max - lens_min
    length = span / (1 + (config.resolution - 1) * (1 - overlap))
    step = length * (1 - overlap)
    return lens_min, length, step


def _possible_run(first: int, last: int, config: LensConfig) -> bool:
    """True when some lens value occupies exactly intervals first..last.

    A value x occupies interval i when lo_i <= x < hi_i, with the
    last interval closed on the right. The run first..last is
    attainable exactly when the x region
    [max(lo_last, hi_{first-1}), min(hi_first, lo_{last+1}))
    is non-empty, with the lens_max endpoint admitted when last is
    the final interval. All comparisons are exact rationals.
    """
    lens_min, length, step = _cover_geometry(config)
    lens_max = Fraction(config.lens_max)
    lower = lens_min + last * step
    if first > 0:
        lower = max(lower, lens_min + (first - 1) * step + length)
    upper = lens_min + first * step + length
    if last < config.resolution - 1:
        upper = min(upper, lens_min + (last + 1) * step)
    if lower < upper:
        return True
    return (
        last == config.resolution - 1
        and lower == upper == lens_max
    )


@dataclass(frozen=True)
class NerveGraph:
    """The Mapper nerve summary of one trace batch, with its config.

    All structural invariants are checked here, not only in
    ``build_graph``: nodes sorted and unique by key, interval
    indices inside the declared cover (plus underflow/overflow),
    support at or above the declared minimum, edge endpoints
    present, shared ids a subset of both endpoint member sets, and
    counts consistent with the member union. A fabricated graph
    must at least be a possible graph.
    """

    config: LensConfig
    nodes: tuple[LensNode, ...]
    edges: tuple[LensEdge, ...]
    trace_count: int
    passed_count: int

    def __post_init__(self) -> None:
        if type(self.config) is not LensConfig:
            raise LensError("config must be an exact LensConfig")
        if type(self.nodes) is not tuple or any(
            type(node) is not LensNode for node in self.nodes
        ):
            raise LensError("nodes must be a tuple of exact LensNode values")
        if type(self.edges) is not tuple or any(
            type(edge) is not LensEdge for edge in self.edges
        ):
            raise LensError("edges must be a tuple of exact LensEdge values")
        trace_count = _exact_int("trace_count", self.trace_count)
        passed_count = _exact_int("passed_count", self.passed_count)
        if trace_count < 0:
            raise LensError("trace_count must be non-negative")
        if not 0 <= passed_count <= trace_count:
            raise LensError(
                f"passed_count ({passed_count}) must be within "
                f"[0, trace_count={trace_count}]"
            )
        keys = [node.key for node in self.nodes]
        if keys != sorted(set(keys)):
            raise LensError("nodes must be sorted and unique by key")
        for node in self.nodes:
            if not -1 <= node.interval_index <= self.config.resolution:
                raise LensError(
                    f"node {node.key} interval_index outside the declared "
                    f"cover [-1, {self.config.resolution}]"
                )
            if node.support < self.config.min_support:
                raise LensError(
                    f"node {node.key} support {node.support} is below the "
                    f"declared min_support {self.config.min_support}; "
                    "sub-support nodes are excluded, not recorded"
                )
        members = {node.key: set(node.member_ids) for node in self.nodes}
        union: set[str] = set()
        for member_set in members.values():
            union |= member_set
        if len(union) > trace_count:
            raise LensError(
                f"node members name {len(union)} traces but trace_count "
                f"is {trace_count}"
            )
        if self.config.min_support == 1 and len(union) != trace_count:
            # With min_support 1 every cluster is retained, so every
            # recorded trace sits in a node. An empty-node graph with
            # a non-zero trace_count is impossible under this config.
            raise LensError(
                "with min_support 1 every trace sits in a retained node; "
                f"node members name {len(union)} traces but trace_count "
                f"is {trace_count}"
            )
        if trace_count == 0 and (self.nodes or self.edges):
            raise LensError("an empty batch has an empty graph")
        edge_keys = [edge.key for edge in self.edges]
        if edge_keys != sorted(set(edge_keys)):
            raise LensError("edges must be sorted and unique by endpoint pair")
        for edge in self.edges:
            for endpoint in (edge.a, edge.b):
                if endpoint not in members:
                    raise LensError(
                        f"edge {edge.key} endpoint {endpoint} is not a node"
                    )
            shared = set(edge.shared_ids)
            if not shared <= members[edge.a] or not shared <= members[edge.b]:
                raise LensError(
                    f"edge {edge.key} shared_ids must be members of both "
                    "endpoint nodes; an edge exists only where a trace "
                    "actually sits in both clusters"
                )
        # Complete nerve: an edge exists exactly where two nodes share
        # a trace, and its shared_ids are the full intersection. A
        # dropped edge or a subset shared_ids list is not a nerve
        # summary of these nodes and is refused.
        expected_edges: dict[tuple[NodeKey, NodeKey], tuple[str, ...]] = {}
        ordered_keys = sorted(members)
        for left_index, a in enumerate(ordered_keys):
            for b in ordered_keys[left_index + 1 :]:
                intersection = members[a] & members[b]
                if intersection:
                    expected_edges[(a, b)] = tuple(sorted(intersection))
        actual_edges = {edge.key: edge.shared_ids for edge in self.edges}
        if actual_edges != expected_edges:
            raise LensError(
                "edges must be the complete nerve of the nodes: one edge "
                "per node pair sharing a trace, shared_ids equal to the "
                f"full member intersection; expected {expected_edges} "
                f"got {actual_edges}"
            )
        # Possible-graph discipline per trace: one turns band, and
        # the observed interval set must be explainable by one lens
        # value. At min_support 1 every cluster is retained, so the
        # observed intervals must be exactly one attainable cover
        # run: a singleton interior node under overlap, for example,
        # cannot occur because every value in an interior interval
        # also sits in a neighbour. Above min_support 1 the observed
        # set must extend to an attainable run that contains no
        # retained node of the same band the trace is absent from.
        # Underflow is attainable only when lens_min is positive:
        # weights and counts are non-negative, so no lens value is
        # ever below zero.
        placements: dict[str, list[NodeKey]] = {}
        for node in self.nodes:
            for member_id in node.member_ids:
                placements.setdefault(member_id, []).append(node.key)
        observed_by_band: dict[int, set[int]] = {}
        for node in self.nodes:
            observed_by_band.setdefault(node.turns_band, set()).add(
                node.interval_index
            )
        for trace_id, keys_for_trace in placements.items():
            bands = {key[1] for key in keys_for_trace}
            if len(bands) != 1:
                raise LensError(
                    f"trace {trace_id!r} sits in turns bands {sorted(bands)}; "
                    "one trace has one turns band"
                )
            band = next(iter(bands))
            intervals = sorted(key[0] for key in keys_for_trace)
            if -1 in intervals or self.config.resolution in intervals:
                if len(intervals) != 1:
                    raise LensError(
                        f"trace {trace_id!r} sits in underflow/overflow and "
                        "a real cover interval; out-of-range membership "
                        "is exclusive"
                    )
                if intervals == [-1] and self.config.lens_min <= 0.0:
                    raise LensError(
                        f"trace {trace_id!r} sits in the underflow node, "
                        "but lens values are non-negative and lens_min "
                        f"is {self.config.lens_min}; underflow cannot "
                        "occur under this config"
                    )
                continue
            observed = set(intervals)
            if self.config.min_support == 1:
                attainable = intervals == list(
                    range(intervals[0], intervals[-1] + 1)
                ) and _possible_run(intervals[0], intervals[-1], self.config)
            else:
                retained = observed_by_band.get(band, set())
                attainable = any(
                    _possible_run(first, last, self.config)
                    and not (
                        set(range(first, last + 1)) & retained - observed
                    )
                    for first in range(intervals[0] + 1)
                    for last in range(
                        intervals[-1], self.config.resolution
                    )
                )
            if not attainable:
                raise LensError(
                    f"trace {trace_id!r} sits in cover intervals "
                    f"{intervals}, which no single lens value can "
                    "occupy under the declared cover; this graph "
                    "cannot be produced by the pipeline"
                )

    @property
    def node_keys(self) -> frozenset[NodeKey]:
        return frozenset(node.key for node in self.nodes)

    @property
    def edge_keys(self) -> frozenset[tuple[NodeKey, NodeKey]]:
        return frozenset(edge.key for edge in self.edges)

    def to_dict(self) -> dict[str, object]:
        return {
            "config": self.config.to_dict(),
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "trace_count": self.trace_count,
            "passed_count": self.passed_count,
        }


def _interval_memberships(
    value: Fraction, config: LensConfig
) -> tuple[int, ...]:
    """Cover intervals containing one lens value.

    Interval length L solves L + (resolution - 1) * L * (1 - overlap)
    = lens_max - lens_min, so the cover spans exactly the declared
    range. Membership is [lo, hi), with the last interval closed on
    the right so lens_max itself is covered. Values outside the
    declared range map to the underflow (-1) or overflow
    (resolution) bin instead of being clamped into a real interval.
    """
    if value < Fraction(config.lens_min):
        return (-1,)
    if value > Fraction(config.lens_max):
        return (config.resolution,)
    # Exact rational arithmetic end to end: the lens value arrives
    # as an exact Fraction and config floats are binary rationals,
    # so every comparison is exact. Float arithmetic made
    # lo + length differ from lens_max for many valid configs and
    # crashed build_graph on a trace exactly at lens_max, and float
    # lens multiplication could round an overflow value back onto
    # lens_max.
    exact_value = value
    lens_min, length, step = _cover_geometry(config)
    memberships: list[int] = []
    for index in range(config.resolution):
        lo = lens_min + index * step
        hi = lo + length
        if lo <= exact_value < hi or (
            index == config.resolution - 1 and exact_value == hi
        ):
            memberships.append(index)
    if not memberships:
        # Floating-point edge: a value inside the declared range must
        # land somewhere; refusing beats silently dropping a trace.
        raise LensError(
            f"lens value {value} inside [{config.lens_min}, "
            f"{config.lens_max}] matched no cover interval"
        )
    return tuple(memberships)


def build_graph(
    records: tuple[TraceRecord, ...], config: LensConfig = LensConfig()
) -> NerveGraph:
    """Run the declared lens -> cover -> cluster -> nerve pipeline."""
    if type(config) is not LensConfig:
        raise LensError("build_graph takes an exact LensConfig")
    if type(records) is not tuple or any(
        type(record) is not TraceRecord for record in records
    ):
        raise LensError("records must be a tuple of exact TraceRecord values")
    seen: set[str] = set()
    for record in records:
        if record.trace_id in seen:
            raise LensError(
                f"duplicate trace_id {record.trace_id!r}; identity reuse "
                "is not two traces and would inflate node support"
            )
        seen.add(record.trace_id)
    clusters: dict[NodeKey, list[str]] = {}
    for record in records:
        band = record.turns // config.turns_band_width
        for interval_index in _interval_memberships(
            _lens_value_exact(record, config), config
        ):
            clusters.setdefault((interval_index, band), []).append(
                record.trace_id
            )
    nodes = tuple(
        LensNode(
            interval_index=key[0],
            turns_band=key[1],
            member_ids=tuple(sorted(member_ids)),
        )
        for key, member_ids in sorted(clusters.items())
        if len(member_ids) >= config.min_support
    )
    node_members = {node.key: set(node.member_ids) for node in nodes}
    edges: list[LensEdge] = []
    keys = sorted(node_members)
    for left_index, a in enumerate(keys):
        for b in keys[left_index + 1 :]:
            shared = node_members[a] & node_members[b]
            if shared:
                edges.append(
                    LensEdge(a=a, b=b, shared_ids=tuple(sorted(shared)))
                )
    return NerveGraph(
        config=config,
        nodes=nodes,
        edges=tuple(edges),
        trace_count=len(records),
        passed_count=sum(1 for record in records if record.passed),
    )


def naive_pass_rate(graph: NerveGraph) -> float:
    """The aggregate this battery exists to distrust, for the record."""
    if type(graph) is not NerveGraph:
        raise LensError("naive_pass_rate takes an exact NerveGraph")
    if graph.trace_count == 0:
        raise LensError("pass rate of an empty batch is undefined")
    return graph.passed_count / graph.trace_count


def _expected_verdict(
    reference: NerveGraph,
    candidate: NerveGraph,
    novel_nodes: tuple[NodeKey, ...],
    novel_edges: tuple[tuple[NodeKey, NodeKey], ...],
) -> Verdict:
    if (
        reference.trace_count == 0
        or candidate.trace_count == 0
        or not reference.nodes
        or not candidate.nodes
    ):
        return Verdict.UNKNOWN
    if novel_nodes or novel_edges:
        return Verdict.FAIL
    coverage_floor = Fraction(
        candidate.config.min_candidate_coverage
    ) * reference.trace_count
    if Fraction(candidate.trace_count) < coverage_floor:
        # Zero novel structure in a candidate far smaller than the
        # reference is truncation until proven otherwise, not a pass.
        return Verdict.UNKNOWN
    return Verdict.PASS


@dataclass(frozen=True)
class LensReport:
    """Novel-structure verdict for one candidate batch vs a reference.

    Bound to the two graphs it summarises: the constructor re-derives
    config, counts, novel/missing structure, pass rates, and verdict
    from ``reference`` and ``candidate`` and refuses any field that
    disagrees. A PASS with arbitrary counts cannot be minted; it
    requires graphs whose candidate structure is a subset of the
    reference structure, both with observed nodes.
    """

    verdict: Verdict
    config: LensConfig
    reference: NerveGraph
    candidate: NerveGraph
    reference_trace_count: int
    candidate_trace_count: int
    novel_nodes: tuple[NodeKey, ...]
    novel_edges: tuple[tuple[NodeKey, NodeKey], ...]
    missing_nodes: tuple[NodeKey, ...]
    missing_edges: tuple[tuple[NodeKey, NodeKey], ...]
    reference_pass_rate: float | None
    candidate_pass_rate: float | None

    def __post_init__(self) -> None:
        if type(self.verdict) is not Verdict:
            raise LensError("verdict must be a Verdict")
        if type(self.config) is not LensConfig:
            raise LensError("config must be an exact LensConfig")
        for name in ("reference_trace_count", "candidate_trace_count"):
            if _exact_int(name, getattr(self, name)) < 0:
                raise LensError(f"{name} must be non-negative")
        for name in ("novel_nodes", "missing_nodes"):
            value = getattr(self, name)
            if type(value) is not tuple:
                raise LensError(f"{name} must be a tuple of node keys")
            keys = [_node_key(f"{name} entry", item) for item in value]
            if keys != sorted(set(keys)):
                raise LensError(f"{name} must be sorted and unique")
        for name in ("novel_edges", "missing_edges"):
            value = getattr(self, name)
            if type(value) is not tuple:
                raise LensError(f"{name} must be a tuple of edge keys")
            pairs: list[tuple[NodeKey, NodeKey]] = []
            for item in value:
                if type(item) is not tuple or len(item) != 2:
                    raise LensError(f"{name} entries must be endpoint pairs")
                a = _node_key(f"{name} entry a", item[0])
                b = _node_key(f"{name} entry b", item[1])
                if not a < b:
                    raise LensError(f"{name} endpoints must satisfy a < b")
                pairs.append((a, b))
            if pairs != sorted(set(pairs)):
                raise LensError(f"{name} must be sorted and unique")
        for name, count in (
            ("reference_pass_rate", self.reference_trace_count),
            ("candidate_pass_rate", self.candidate_trace_count),
        ):
            rate = getattr(self, name)
            if count == 0:
                if rate is not None:
                    raise LensError(f"{name} must be None for an empty batch")
            elif rate is None or not 0.0 <= _exact_number(name, rate) <= 1.0:
                raise LensError(f"{name} must be a rate in [0, 1]")
        if type(self.reference) is not NerveGraph or type(
            self.candidate
        ) is not NerveGraph:
            raise LensError(
                "reference and candidate must be exact NerveGraph values; "
                "a report is bound to the graphs it summarises"
            )
        if self.reference.config != self.candidate.config:
            raise LensError(
                "reference and candidate were built under different "
                "declared configs; graphs from different instruments are "
                "not comparable"
            )
        if self.config != self.candidate.config:
            raise LensError(
                "config must be the declared config both graphs were "
                "built under"
            )
        expected_counts = (
            self.reference.trace_count,
            self.candidate.trace_count,
        )
        if (
            self.reference_trace_count,
            self.candidate_trace_count,
        ) != expected_counts:
            raise LensError(
                "trace counts must match the bound graphs, expected "
                f"reference={expected_counts[0]} "
                f"candidate={expected_counts[1]}"
            )
        expected_structure = (
            tuple(sorted(self.candidate.node_keys - self.reference.node_keys)),
            tuple(sorted(self.candidate.edge_keys - self.reference.edge_keys)),
            tuple(sorted(self.reference.node_keys - self.candidate.node_keys)),
            tuple(sorted(self.reference.edge_keys - self.candidate.edge_keys)),
        )
        actual_structure = (
            self.novel_nodes,
            self.novel_edges,
            self.missing_nodes,
            self.missing_edges,
        )
        if actual_structure != expected_structure:
            raise LensError(
                "novel/missing structure must be the set difference of "
                "the bound graphs, expected novel_nodes="
                f"{expected_structure[0]} novel_edges="
                f"{expected_structure[1]} missing_nodes="
                f"{expected_structure[2]} missing_edges="
                f"{expected_structure[3]}"
            )
        for name, graph in (
            ("reference_pass_rate", self.reference),
            ("candidate_pass_rate", self.candidate),
        ):
            expected_rate = (
                graph.passed_count / graph.trace_count
                if graph.trace_count
                else None
            )
            rate = getattr(self, name)
            if rate is not None:
                rate = _exact_number(name, rate)
                object.__setattr__(self, name, rate)
            if rate != expected_rate:
                raise LensError(
                    f"{name} must be the bound graph pass rate "
                    f"{expected_rate}, got {rate}"
                )
        expected_verdict = _expected_verdict(
            self.reference, self.candidate, self.novel_nodes, self.novel_edges
        )
        if self.verdict is not expected_verdict:
            raise LensError(
                f"verdict {self.verdict.value} does not match the verdict "
                "recomputed from the bound graphs "
                f"({expected_verdict.value}); PASS requires zero novel "
                "structure against non-empty reference and candidate "
                "graphs with observed nodes at or above the declared "
                "candidate coverage floor, FAIL requires novel "
                "structure, UNKNOWN is only for an empty, "
                "structureless, or below-coverage-floor side"
            )

    @property
    def release_allowed(self) -> bool:
        """Only PASS releases. FAIL and UNKNOWN both need a human."""
        return self.verdict is Verdict.PASS

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "release_allowed": self.release_allowed,
            "config": self.config.to_dict(),
            "reference_trace_count": self.reference_trace_count,
            "candidate_trace_count": self.candidate_trace_count,
            "novel_nodes": [list(key) for key in self.novel_nodes],
            "novel_edges": [
                [list(a), list(b)] for a, b in self.novel_edges
            ],
            "missing_nodes": [list(key) for key in self.missing_nodes],
            "missing_edges": [
                [list(a), list(b)] for a, b in self.missing_edges
            ],
            "reference_pass_rate": self.reference_pass_rate,
            "candidate_pass_rate": self.candidate_pass_rate,
            "reference_graph": self.reference.to_dict(),
            "candidate_graph": self.candidate.to_dict(),
        }


def compare_graphs(reference: NerveGraph, candidate: NerveGraph) -> LensReport:
    """Gate a candidate batch on novel node/edge structure.

    Refuses graphs built under different declared configs. Novel
    structure FAILs (human review before release); missing structure
    is reported only; an empty side is UNKNOWN.
    """
    if type(reference) is not NerveGraph or type(candidate) is not NerveGraph:
        raise LensError("compare_graphs takes exact NerveGraph values")
    if reference.config != candidate.config:
        raise LensError(
            "reference and candidate were built under different declared "
            f"configs (reference={reference.config.to_dict()} "
            f"candidate={candidate.config.to_dict()}); graphs from "
            "different instruments are not comparable"
        )
    novel_nodes = tuple(sorted(candidate.node_keys - reference.node_keys))
    novel_edges = tuple(sorted(candidate.edge_keys - reference.edge_keys))
    missing_nodes = tuple(sorted(reference.node_keys - candidate.node_keys))
    missing_edges = tuple(sorted(reference.edge_keys - candidate.edge_keys))
    verdict = _expected_verdict(
        reference, candidate, novel_nodes, novel_edges
    )
    return LensReport(
        verdict=verdict,
        config=candidate.config,
        reference=reference,
        candidate=candidate,
        reference_trace_count=reference.trace_count,
        candidate_trace_count=candidate.trace_count,
        novel_nodes=novel_nodes,
        novel_edges=novel_edges,
        missing_nodes=missing_nodes,
        missing_edges=missing_edges,
        reference_pass_rate=(
            naive_pass_rate(reference) if reference.trace_count else None
        ),
        candidate_pass_rate=(
            naive_pass_rate(candidate) if candidate.trace_count else None
        ),
    )


@dataclass(frozen=True)
class LensCase:
    """One declared comparison: config, reference batch, candidate batch."""

    config: LensConfig
    reference: tuple[TraceRecord, ...]
    candidate: tuple[TraceRecord, ...]

    def __post_init__(self) -> None:
        if type(self.config) is not LensConfig:
            raise LensError("config must be an exact LensConfig")
        for name in ("reference", "candidate"):
            value = getattr(self, name)
            if type(value) is not tuple or any(
                type(record) is not TraceRecord for record in value
            ):
                raise LensError(
                    f"{name} must be a tuple of exact TraceRecord values"
                )
            ids = [record.trace_id for record in value]
            if len(set(ids)) != len(ids):
                raise LensError(
                    f"{name} carries duplicate trace_id values; identity "
                    "reuse is not two traces"
                )


def audit_case(case: LensCase) -> LensReport:
    """Build both nerve graphs under the declared config and compare."""
    if type(case) is not LensCase:
        raise LensError("audit_case takes an exact LensCase")
    return compare_graphs(
        build_graph(case.reference, case.config),
        build_graph(case.candidate, case.config),
    )


def render_summary(report: LensReport) -> str:
    if type(report) is not LensReport:
        raise LensError("render_summary takes an exact LensReport")
    lines = [
        (
            f"failure-mode-lens verdict: {report.verdict.value} "
            f"release_allowed={str(report.release_allowed).lower()}"
        ),
        (
            f"traces reference={report.reference_trace_count} "
            f"candidate={report.candidate_trace_count} "
            f"reference_pass_rate={report.reference_pass_rate} "
            f"candidate_pass_rate={report.candidate_pass_rate}"
        ),
        (
            "declared config: "
            + " ".join(
                f"{key}={value}" for key, value in report.config.to_dict().items()
            )
        ),
    ]
    candidate_nodes = {node.key: node for node in report.candidate.nodes}
    for key in report.novel_nodes:
        node = candidate_nodes.get(key)
        support = node.support if node is not None else 0
        members = ",".join(node.member_ids) if node is not None else ""
        turns_lo = key[1] * report.config.turns_band_width
        turns_hi = turns_lo + report.config.turns_band_width - 1
        lines.append(
            f"  NOVEL_NODE interval={key[0]} turns_band={key[1]} "
            f"turns={turns_lo}-{turns_hi} support={support} "
            f"members={members}"
        )
    for a, b in report.novel_edges:
        lines.append(f"  NOVEL_EDGE {a} -- {b}")
    for key in report.missing_nodes:
        lines.append(
            f"  MISSING_NODE interval={key[0]} turns_band={key[1]} "
            "(reported, not gated)"
        )
    for a, b in report.missing_edges:
        lines.append(f"  MISSING_EDGE {a} -- {b} (reported, not gated)")
    lines.append(
        "  scope: structural novelty only; support shifts, prevalence, "
        "and pass-rate movement are not gated by this battery"
    )
    if report.verdict is Verdict.FAIL:
        lines.append(
            "  novel regime: human review required before release"
        )
    elif report.verdict is Verdict.UNKNOWN:
        lines.append(
            "  empty, structureless, or below-coverage-floor reference "
            "or candidate: no baseline, no release"
        )
    return "\n".join(lines)


# --- strict JSON authoring -------------------------------------------------
# Unknown keys, duplicate keys, wrong types, and non-finite numbers
# fail at authoring time. The config may be omitted only as a whole,
# in which case the declared defaults are part of the record. A
# present config must declare every field: a partial config would
# silently inherit instrument parameters the author never declared.

_CASE_KEYS = frozenset({"config", "reference", "candidate"})
_CONFIG_KEYS = frozenset(
    {
        "retry_weight",
        "error_weight",
        "lens_min",
        "lens_max",
        "resolution",
        "overlap",
        "turns_band_width",
        "min_support",
        "min_candidate_coverage",
    }
)
_RECORD_KEYS = frozenset(
    {"trace_id", "retries", "tool_errors", "turns", "passed"}
)


def _as_object(value: object, label: str) -> dict[str, object]:
    if type(value) is not dict:
        raise LensError(f"{label} must be an object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if type(key) is not str:
            raise LensError(f"{label}: keys must be strings")
        result[key] = item
    return result


def _reject_unknown(
    obj: dict[str, object], allowed: frozenset[str], label: str
) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise LensError(f"{label}: unknown keys {unknown}")


def _config_from_json(value: object) -> LensConfig:
    if value is None:
        return LensConfig()
    obj = _as_object(value, "config")
    _reject_unknown(obj, _CONFIG_KEYS, "config")
    missing = sorted(_CONFIG_KEYS - set(obj))
    if missing:
        raise LensError(
            f"config: missing keys {missing}; a present config must "
            "declare every instrument parameter"
        )
    return LensConfig(
        retry_weight=_exact_number("config.retry_weight", obj["retry_weight"]),
        error_weight=_exact_number("config.error_weight", obj["error_weight"]),
        lens_min=_exact_number("config.lens_min", obj["lens_min"]),
        lens_max=_exact_number("config.lens_max", obj["lens_max"]),
        resolution=_exact_int("config.resolution", obj["resolution"]),
        overlap=_exact_number("config.overlap", obj["overlap"]),
        turns_band_width=_exact_int(
            "config.turns_band_width", obj["turns_band_width"]
        ),
        min_support=_exact_int("config.min_support", obj["min_support"]),
        min_candidate_coverage=_exact_number(
            "config.min_candidate_coverage", obj["min_candidate_coverage"]
        ),
    )


def _record_from_json(value: object, label: str) -> TraceRecord:
    obj = _as_object(value, label)
    _reject_unknown(obj, _RECORD_KEYS, label)
    missing = sorted(_RECORD_KEYS - set(obj))
    if missing:
        raise LensError(f"{label}: missing keys {missing}")
    passed = obj["passed"]
    if type(passed) is not bool:
        raise LensError(f"{label}.passed must be a bool")
    return TraceRecord(
        trace_id=_exact_id(f"{label}.trace_id", obj["trace_id"]),
        retries=_exact_int(f"{label}.retries", obj["retries"]),
        tool_errors=_exact_int(f"{label}.tool_errors", obj["tool_errors"]),
        turns=_exact_int(f"{label}.turns", obj["turns"]),
        passed=passed,
    )


def _batch_from_json(value: object, label: str) -> tuple[TraceRecord, ...]:
    if type(value) is not list:
        raise LensError(f"{label} must be a list of trace records")
    return tuple(
        _record_from_json(item, f"{label}[{index}]")
        for index, item in enumerate(value)
    )


def case_from_json(text: str) -> LensCase:
    """Parse a case strictly; malformed input fails at authoring."""
    if type(text) is not str:
        raise LensError("case_from_json takes a JSON string")

    def _reject_constant(name: str) -> object:
        raise LensError(f"non-finite number {name} is not valid telemetry")

    def _no_duplicate_keys(
        pairs: list[tuple[str, object]],
    ) -> dict[str, object]:
        obj: dict[str, object] = {}
        for key, item in pairs:
            if key in obj:
                raise LensError(
                    f"duplicate JSON key {key!r}; a repeated key would "
                    "let one declared value shadow another"
                )
            obj[key] = item
        return obj

    try:
        parsed: object = json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except json.JSONDecodeError as e:
        raise LensError(f"invalid JSON: {e}") from e
    obj = _as_object(parsed, "case")
    _reject_unknown(obj, _CASE_KEYS, "case")
    for label in ("reference", "candidate"):
        if label not in obj:
            raise LensError(f"case: {label} is required")
    return LensCase(
        config=_config_from_json(obj.get("config")),
        reference=_batch_from_json(obj["reference"], "reference"),
        candidate=_batch_from_json(obj["candidate"], "candidate"),
    )
