"""Data models for eval suites and results."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agenteval_bench.cold_start import ColdStartManifest
from agenteval_bench.evaluator_matrix import (
    EvaluatorClass,
    EvaluatorMatrix,
    EvaluatorMatrixError,
    FailureMode,
    default_evaluator_matrix,
    load_evaluator_matrix,
)
from agenteval_bench.fanout import (
    FanOutConfig,
    FanOutError,
    default_fanout_config,
    parse_fanout_config,
    validate_fanout_config,
)

# Dimensions a single eval case can be tagged with. Reliability is a
# cross-run property (agreement across repeated runs), and cost comes from
# a per-case cost function, so neither is a case tag. Lives here, in the
# model layer, so models never depend on the decision layer for it.
CASE_DIMENSIONS: frozenset[str] = frozenset({"quality", "safety"})


@dataclass
class ExpectedOutput:
    """What the agent output should look like."""

    exact: str | None = None
    contains: list[str] = field(default_factory=list)
    regex: str | None = None
    json_schema: dict[str, Any] | None = None


@dataclass
class RubricCriterion:
    """A single grading criterion."""

    criterion: str
    weight: float = 1.0
    description: str = ""


@dataclass
class CostBound:
    """Token cost limits for an eval run."""

    max_input_tokens: int = 1500
    max_output_tokens: int = 120


@dataclass
class EvalCase:
    """A single test case within an eval suite."""

    id: str
    input: str
    expected: ExpectedOutput = field(default_factory=ExpectedOutput)
    rubric: list[RubricCriterion] = field(default_factory=list)
    skip: bool = False
    # Recorded agent output, for replay suites scored in CI without a live agent.
    output: str | None = None
    # Recorded agent outputs under the perturbed regimes (arena#53):
    # output_light is the agent's answer to the lightly-perturbed input,
    # output_adversarial to the fully-adversarial input. The triple-regime
    # replay runner scores all three; a missing recording makes that
    # regime unmeasured, never silently dropped.
    output_light: str | None = None
    output_adversarial: str | None = None
    # Recorded perturbed inputs the recordings answer (arena#53):
    # input_light is the lightly-perturbed input the agent ran on,
    # input_adversarial the fully-adversarial one. The replay runner
    # verifies each recorded input equals perturb_input() for the
    # seed before scoring; a missing recorded input leaves that
    # regime UNMEASURED, and a mismatched one is refused outright.
    # New fields sit between output_adversarial and dimension: every
    # in-repo EvalCase construction uses keyword arguments (verified),
    # so no positional caller can silently mis-bind them.
    input_light: str | None = None
    input_adversarial: str | None = None
    # Which decision dimension this case measures ("quality" or "safety").
    # Reliability is a cross-run property and cost comes from a per-case
    # cost function, so neither is a case tag (see CASE_DIMENSIONS).
    dimension: str = "quality"
    # Recorded per-case cost in the policy's cost units (e.g. dollars).
    # None means the cost of this case was not measured.
    cost: float | None = None
    # Evaluator selection (arena#69): the failure mode this case exists
    # to detect, the evaluator class assigned to it, and the recorded
    # justification a heavier-than-prescribed evaluator requires. The
    # matrix check itself runs at suite load and before a run scores
    # anything (a suite may carry its own registry), so construction
    # only checks the fields are individually well-formed.
    failure_mode: FailureMode | None = None
    evaluator: EvaluatorClass | None = None
    evaluator_justification: str | None = None

    def __post_init__(self) -> None:
        if self.dimension not in CASE_DIMENSIONS:
            raise ValueError(
                f"Invalid case dimension {self.dimension!r} for case {self.id!r}: "
                f"expected one of {sorted(CASE_DIMENSIONS)}"
            )
        if self.cost is not None and self.cost < 0:
            raise ValueError(
                f"Invalid cost {self.cost!r} for case {self.id!r}: expected >= 0"
            )
        if self.failure_mode is not None and not isinstance(
            self.failure_mode, FailureMode
        ):
            raise TypeError(
                f"Invalid failure_mode {self.failure_mode!r} for case "
                f"{self.id!r}: expected a FailureMode"
            )
        if self.evaluator is not None and not isinstance(
            self.evaluator, EvaluatorClass
        ):
            raise TypeError(
                f"Invalid evaluator {self.evaluator!r} for case {self.id!r}: "
                "expected an EvaluatorClass"
            )
        if self.evaluator_justification is not None and (
            not isinstance(self.evaluator_justification, str)
            or not self.evaluator_justification.strip()
        ):
            raise ValueError(
                f"Invalid evaluator_justification for case {self.id!r}: "
                "expected non-empty text"
            )


def _parse_dimension(case_data: dict[str, Any]) -> str:
    """Validate a case's decision dimension at the YAML boundary.

    Only "quality" and "safety" are case tags. A typo must fail loudly
    here, not silently score as quality downstream.
    """
    dimension = case_data.get("dimension", "quality")
    if not isinstance(dimension, str) or dimension not in CASE_DIMENSIONS:
        raise ValueError(
            f"Invalid case dimension {dimension!r} for case "
            f"{case_data.get('id')!r}: expected one of {sorted(CASE_DIMENSIONS)}"
        )
    return dimension


def _parse_cost(case_data: dict[str, Any]) -> float | None:
    """Validate a case's recorded cost at the YAML boundary."""
    cost = case_data.get("cost")
    if cost is None:
        return None
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        raise TypeError(
            f"Invalid cost {cost!r} for case {case_data.get('id')!r}: expected a number"
        )
    if cost < 0:
        raise ValueError(
            f"Invalid cost {cost!r} for case {case_data.get('id')!r}: expected >= 0"
        )
    return float(cost)


def _parse_failure_mode(case_data: dict[str, Any]) -> FailureMode | None:
    """Validate a case's declared failure mode at the YAML boundary."""
    raw = case_data.get("failure_mode")
    if raw is None:
        return None
    try:
        return FailureMode(raw)
    except ValueError:
        raise EvaluatorMatrixError(
            f"Invalid failure_mode {raw!r} for case {case_data.get('id')!r}: "
            f"expected one of {[mode.value for mode in FailureMode]}"
        ) from None


def _parse_evaluator(case_data: dict[str, Any]) -> EvaluatorClass | None:
    """Validate a case's assigned evaluator at the YAML boundary."""
    raw = case_data.get("evaluator")
    if raw is None:
        return None
    try:
        return EvaluatorClass(raw)
    except ValueError:
        raise EvaluatorMatrixError(
            f"Invalid evaluator {raw!r} for case {case_data.get('id')!r}: "
            f"expected one of {[kind.value for kind in EvaluatorClass]}"
        ) from None


def _parse_evaluator_justification(case_data: dict[str, Any]) -> str | None:
    """Validate a case's evaluator justification at the YAML boundary."""
    if "justification" in case_data and "evaluator_justification" in case_data:
        raise EvaluatorMatrixError(
            f"Case {case_data.get('id')!r} sets both justification and "
            "evaluator_justification: keep one"
        )
    raw = case_data.get("justification", case_data.get("evaluator_justification"))
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise EvaluatorMatrixError(
            f"Invalid justification for case {case_data.get('id')!r}: "
            "expected non-empty text"
        )
    return raw


@dataclass
class EvalSuite:
    """A collection of eval cases loaded from YAML."""

    name: str
    version: int = 1
    cases: list[EvalCase] = field(default_factory=list)
    cost_bound: CostBound = field(default_factory=CostBound)
    # Evaluator matrix (arena#69): when True, every case must declare a
    # failure_mode. YAML suites default to True; only an explicit
    # ``require_failure_mode: false`` opts out. Programmatic suites
    # default to False (the author is code, and declared cases are
    # still checked). ``evaluator_matrix_path`` is the registry the suite
    # referenced (relative to the suite file); ``matrix`` is the loaded
    # registry the runner enforces. Both None means the shipped default
    # registry applies to any case that declares a failure mode.
    require_failure_mode: bool = False
    evaluator_matrix_path: str | None = None
    matrix: EvaluatorMatrix | None = field(default=None, repr=False, compare=False)
    # Bounded fan-out (arena#90): separate declared ceilings for
    # judge calls (rate limits / cost) and case dispatch (CPU), each
    # with its rationale. Suites that declare no ``fan_out`` block get
    # the shipped sequential defaults; a declared block must declare
    # both points or the load is refused. The runner re-validates
    # before any case runs, so a programmatically built suite cannot
    # smuggle an undeclared fan-out past the YAML gate.
    fan_out: FanOutConfig = field(default_factory=default_fanout_config)

    def __post_init__(self) -> None:
        if not isinstance(self.fan_out, FanOutConfig):
            raise FanOutError(
                f"Invalid fan_out {self.fan_out!r} for suite "
                f"{self.name!r}: expected a FanOutConfig declaring "
                "judge_calls and case_dispatch ceilings"
            )
        validate_fanout_config(self.fan_out)

    @classmethod
    def from_yaml(cls, path: str) -> EvalSuite:
        """Load an eval suite from a YAML file."""
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict):
            raise TypeError(f"Invalid eval suite: expected mapping, got {type(data).__name__}")

        cases = []
        for case_data in data.get("cases", []):
            expected_data = case_data.get("expected", {})
            expected = ExpectedOutput(
                exact=expected_data.get("exact"),
                contains=expected_data.get("contains", []),
                regex=expected_data.get("regex"),
                json_schema=expected_data.get("json_schema"),
            )
            rubric = [
                RubricCriterion(
                    criterion=r["criterion"],
                    weight=r.get("weight", 1.0),
                    description=r.get("description", ""),
                )
                for r in case_data.get("rubric", [])
            ]
            cases.append(
                EvalCase(
                    id=case_data["id"],
                    input=case_data["input"],
                    expected=expected,
                    rubric=rubric,
                    skip=case_data.get("skip", False),
                    output=case_data.get("output"),
                    output_light=case_data.get("output_light"),
                    output_adversarial=case_data.get("output_adversarial"),
                    input_light=case_data.get("input_light"),
                    input_adversarial=case_data.get("input_adversarial"),
                    dimension=_parse_dimension(case_data),
                    cost=_parse_cost(case_data),
                    failure_mode=_parse_failure_mode(case_data),
                    evaluator=_parse_evaluator(case_data),
                    evaluator_justification=_parse_evaluator_justification(
                        case_data
                    ),
                )
            )

        require_failure_mode = data.get("require_failure_mode", True)
        if not isinstance(require_failure_mode, bool):
            raise TypeError(
                f"Invalid require_failure_mode {require_failure_mode!r}: "
                "expected true or false"
            )
        matrix_path = data.get("evaluator_matrix")
        if matrix_path is not None and (
            not isinstance(matrix_path, str) or not matrix_path.strip()
        ):
            raise TypeError(
                f"Invalid evaluator_matrix {matrix_path!r}: expected a path"
            )
        matrix = (
            load_evaluator_matrix(Path(path).parent / matrix_path)
            if matrix_path is not None
            else default_evaluator_matrix()
        )
        if matrix_path is not None:
            matrix.validate_not_weaker_than(default_evaluator_matrix())
        # Authoring-time gate (arena#69): a case whose evaluator
        # violates the matrix fails here, before any run can score it.
        for case in cases:
            if require_failure_mode and case.failure_mode is None:
                raise EvaluatorMatrixError(
                    f"Case {case.id!r} declares no failure_mode, but suite "
                    f"{data['name']!r} sets require_failure_mode: true"
                )
            matrix.validate_case(
                case.id,
                case.failure_mode,
                case.evaluator,
                case.evaluator_justification,
            )

        cost_data = data.get("cost_bound", {})
        cost_bound = CostBound(
            max_input_tokens=cost_data.get("max_input_tokens", 1500),
            max_output_tokens=cost_data.get("max_output_tokens", 120),
        )

        # Bounded fan-out (arena#90): a declared ``fan_out`` block must
        # declare both points with ceiling, rationale, and bound
        # axis; anything partial is refused here, at load time.
        fan_out = (
            parse_fanout_config(data["fan_out"])
            if "fan_out" in data
            else default_fanout_config()
        )

        return cls(
            name=data["name"],
            version=data.get("version", 1),
            cases=cases,
            cost_bound=cost_bound,
            require_failure_mode=require_failure_mode,
            evaluator_matrix_path=matrix_path,
            matrix=matrix,
            fan_out=fan_out,
        )


@dataclass
class EvalResult:
    """Score for a single eval case."""

    case_id: str
    passed: bool
    score: float  # 0.0 to 1.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    """Aggregate result for an entire eval run."""

    suite_name: str
    results: list[EvalResult] = field(default_factory=list)
    total: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    # None when no case entered the headline (e.g. every case
    # cold-quarantined, arena#104): never a fabricated 0.0.
    pass_rate: float | None = 0.0
    # Cold-start accounting (arena#104): present exactly when the
    # run graded through a declared warmup gate. Quarantined cases
    # are in ``results`` with their serving state, excluded from
    # passed/failed/pass_rate, and counted in the manifest.
    cold_start_manifest: ColdStartManifest | None = None

    def evaluator_mix(self) -> dict[str, int]:
        """Scored cases per evaluator class (arena#69 provenance).

        Separates which evaluator produced each score, so the evaluator
        mix of a run is visible per benchmark version. Skipped cases
        produced no score and are not counted.
        """
        mix: dict[str, int] = {}
        for result in self.results:
            if result.details.get("skipped"):
                continue
            evaluator = result.details.get("evaluator")
            key = evaluator if isinstance(evaluator, str) else "undeclared"
            mix[key] = mix.get(key, 0) + 1
        return dict(sorted(mix.items()))

    def summary(self) -> str:
        """Return a human-readable summary."""
        lines = [
            f"Suite: {self.suite_name}",
            (
                f"Total: {self.total} | Passed: {self.passed} | "
                f"Failed: {self.failed} | Skipped: {self.skipped}"
            ),
            (
                f"Pass rate: {self.pass_rate:.1%}"
                if self.pass_rate is not None
                else "Pass rate: n/a (no case scored into the headline)"
            ),
        ]
        if self.cold_start_manifest is not None:
            manifest = self.cold_start_manifest
            lines.append(
                f"Cold-start: warmup {manifest.warmup_probes_sent} probe(s) "
                f"sent, {manifest.quarantine_count} quarantined, "
                f"{len(manifest.restart_events)} restart(s)"
            )
        mix = self.evaluator_mix()
        if mix:
            lines.append(
                "Evaluators: "
                + ", ".join(f"{name}={count}" for name, count in mix.items())
            )
        return "\n".join(lines)
