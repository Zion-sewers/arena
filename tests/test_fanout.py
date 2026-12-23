"""Bounded fan-out (arena#90): declared ceilings, held under load.

Acceptance under test:
- every fan-out point declares ceiling + rationale + bound axis, and
  the deterministic config check rejects a missing ceiling or
  rationale before any case runs;
- injecting 10x case count does not increase worker count anywhere;
- judge-call and compute fan-out carry separate ceilings with
  separate rationales; a single global ceiling fails.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from agenteval_bench.engine import EvalRunner
from agenteval_bench.fanout import (
    BoundAxis,
    FanOutCeiling,
    FanOutConfig,
    FanOutError,
    bounded_map,
    default_fanout_config,
    parse_fanout_config,
    worker_count,
)
from agenteval_bench.models import EvalCase, EvalSuite, ExpectedOutput


def _judge(ceiling: int = 2) -> FanOutCeiling:
    return FanOutCeiling(
        ceiling=ceiling,
        rationale="Provider quota bounds concurrent judge calls.",
        bound_axis=BoundAxis.RATE_LIMIT_COST,
    )


def _compute(ceiling: int = 3) -> FanOutCeiling:
    return FanOutCeiling(
        ceiling=ceiling,
        rationale="CPU-bound dispatch; agent function is thread-safe.",
        bound_axis=BoundAxis.CPU,
    )


def _config(case_ceiling: int = 3, judge_ceiling: int = 2) -> FanOutConfig:
    return FanOutConfig(
        judge_calls=_judge(judge_ceiling),
        case_dispatch=_compute(case_ceiling),
    )


def _suite(case_count: int, config: FanOutConfig) -> EvalSuite:
    return EvalSuite(
        name="fanout-suite",
        cases=[
            EvalCase(
                id=f"case-{i}",
                input=f"input-{i}",
                expected=ExpectedOutput(exact=f"output-{i}"),
            )
            for i in range(case_count)
        ],
        fan_out=config,
    )


class _PeakCounter:
    """Agent function that records peak live concurrency.

    The first ``ceiling`` arrivals wait for each other, so a dispatch
    that really fans out reaches the ceiling deterministically instead
    of depending on scheduler timing.
    """

    def __init__(self, ceiling: int) -> None:
        self.ceiling = ceiling
        self.calls = 0
        self.peak = 0
        self._live = 0
        self._lock = threading.Lock()
        self._full = threading.Event()

    def __call__(self, prompt: str) -> str:
        with self._lock:
            self.calls += 1
            self._live += 1
            self.peak = max(self.peak, self._live)
            if self._live >= self.ceiling:
                self._full.set()
        self._full.wait(timeout=5)
        with self._lock:
            self._live -= 1
        return prompt.replace("input", "output")


# --- declaration validity -------------------------------------------------


@pytest.mark.parametrize("ceiling", [0, -1, True, 2.0, "4", None])
def test_ceiling_must_be_a_positive_integer(ceiling: object) -> None:
    with pytest.raises(FanOutError):
        FanOutCeiling(
            ceiling=ceiling,  # type: ignore[arg-type]
            rationale="Recorded reason.",
            bound_axis=BoundAxis.CPU,
        )


@pytest.mark.parametrize("rationale", ["", "   ", None, 4])
def test_rationale_must_be_recorded_text(rationale: object) -> None:
    with pytest.raises(FanOutError, match="rationale"):
        FanOutCeiling(
            ceiling=2,
            rationale=rationale,  # type: ignore[arg-type]
            bound_axis=BoundAxis.CPU,
        )


def test_bound_axis_must_be_typed() -> None:
    with pytest.raises(FanOutError, match="BoundAxis"):
        FanOutCeiling(
            ceiling=2,
            rationale="Recorded reason.",
            bound_axis="cpu",  # type: ignore[arg-type]
        )


def test_single_global_ceiling_is_refused() -> None:
    shared = _compute()
    with pytest.raises(FanOutError):
        FanOutConfig(judge_calls=shared, case_dispatch=shared)


def test_judge_and_compute_bind_on_different_axes() -> None:
    with pytest.raises(FanOutError, match="separate ceilings"):
        FanOutConfig(judge_calls=_compute(), case_dispatch=_compute())
    with pytest.raises(FanOutError, match="separate ceilings"):
        FanOutConfig(judge_calls=_judge(), case_dispatch=_judge())


def test_separate_ceilings_with_separate_rationales_are_accepted() -> None:
    config = _config(case_ceiling=3, judge_ceiling=2)
    assert config.case_dispatch.ceiling == 3
    assert config.judge_calls.ceiling == 2
    assert config.case_dispatch.rationale != config.judge_calls.rationale


def test_defaults_are_sequential_with_recorded_rationales() -> None:
    config = default_fanout_config()
    assert config.case_dispatch.ceiling == 1
    assert config.judge_calls.ceiling == 1
    assert config.case_dispatch.rationale.strip()
    assert config.judge_calls.rationale.strip()
    assert config.judge_calls.bound_axis is BoundAxis.RATE_LIMIT_COST
    assert config.case_dispatch.bound_axis is BoundAxis.CPU


# --- YAML boundary ---------------------------------------------------------


def _yaml_suite(tmp_path: Path, fan_out_block: str) -> str:
    path = tmp_path / "suite.yaml"
    path.write_text(
        "name: yaml-fanout\n"
        "cases:\n"
        "  - id: case-1\n"
        "    failure_mode: labeled_target\n"
        "    evaluator: reference\n"
        "    input: hello\n"
        "    expected:\n"
        "      exact: world\n"
        + fan_out_block
    )
    return str(path)


_VALID_BLOCK = """fan_out:
  judge_calls:
    ceiling: 4
    rationale: "Provider quota is four concurrent judge calls."
    bound_axis: rate_limit_cost
  case_dispatch:
    ceiling: 3
    rationale: "Agent function is thread-safe; three workers saturate CPU."
    bound_axis: cpu
"""


def test_yaml_fan_out_block_is_loaded(tmp_path: Path) -> None:
    suite = EvalSuite.from_yaml(_yaml_suite(tmp_path, _VALID_BLOCK))
    assert suite.fan_out.judge_calls.ceiling == 4
    assert suite.fan_out.case_dispatch.ceiling == 3


def test_yaml_without_fan_out_gets_declared_defaults(tmp_path: Path) -> None:
    suite = EvalSuite.from_yaml(_yaml_suite(tmp_path, ""))
    assert suite.fan_out == default_fanout_config()


@pytest.mark.parametrize(
    "block",
    [
        # judge point missing entirely
        """fan_out:
  case_dispatch:
    ceiling: 3
    rationale: "CPU."
    bound_axis: cpu
""",
        # ceiling missing
        """fan_out:
  judge_calls:
    rationale: "Quota."
    bound_axis: rate_limit_cost
  case_dispatch:
    ceiling: 3
    rationale: "CPU."
    bound_axis: cpu
""",
        # rationale missing
        """fan_out:
  judge_calls:
    ceiling: 4
    bound_axis: rate_limit_cost
  case_dispatch:
    ceiling: 3
    rationale: "CPU."
    bound_axis: cpu
""",
        # rationale blank
        """fan_out:
  judge_calls:
    ceiling: 4
    rationale: "  "
    bound_axis: rate_limit_cost
  case_dispatch:
    ceiling: 3
    rationale: "CPU."
    bound_axis: cpu
""",
        # unknown point (typo would silently drop a declaration)
        """fan_out:
  judge_call:
    ceiling: 4
    rationale: "Quota."
    bound_axis: rate_limit_cost
  case_dispatch:
    ceiling: 3
    rationale: "CPU."
    bound_axis: cpu
""",
        # judge bound on the compute axis: one global rule in disguise
        """fan_out:
  judge_calls:
    ceiling: 4
    rationale: "Quota."
    bound_axis: cpu
  case_dispatch:
    ceiling: 3
    rationale: "CPU."
    bound_axis: cpu
""",
        # ceiling as text / float / bool
        """fan_out:
  judge_calls:
    ceiling: "4"
    rationale: "Quota."
    bound_axis: rate_limit_cost
  case_dispatch:
    ceiling: 3
    rationale: "CPU."
    bound_axis: cpu
""",
    ],
)
def test_yaml_fan_out_violations_refused_at_load(
    tmp_path: Path, block: str
) -> None:
    with pytest.raises(FanOutError):
        EvalSuite.from_yaml(_yaml_suite(tmp_path, block))


def test_parse_rejects_non_mapping_and_extra_keys() -> None:
    with pytest.raises(FanOutError):
        parse_fanout_config([("judge_calls", {})])
    with pytest.raises(FanOutError):
        parse_fanout_config(
            {
                "judge_calls": {
                    "ceiling": 2,
                    "rationale": "Quota.",
                    "bound_axis": "rate_limit_cost",
                    "workers": 99,
                },
                "case_dispatch": {
                    "ceiling": 3,
                    "rationale": "CPU.",
                    "bound_axis": "cpu",
                },
            }
        )


# --- the check runs before any case ---------------------------------------


def test_runner_refuses_mutated_declaration_before_any_case() -> None:
    config = _config()
    suite = _suite(5, config)
    # Bypass the frozen guard the way a determined caller could; the
    # runner re-validates, so the refusal still precedes dispatch.
    object.__setattr__(config.case_dispatch, "rationale", "")
    agent = _PeakCounter(ceiling=3)
    with pytest.raises(FanOutError, match="rationale"):
        EvalRunner().run(suite, agent)
    assert agent.calls == 0


def test_runner_refuses_undeclared_fan_out_before_any_case() -> None:
    suite = _suite(5, _config())
    suite.fan_out = None  # type: ignore[assignment]
    agent = _PeakCounter(ceiling=3)
    with pytest.raises(FanOutError, match="fan_out"):
        EvalRunner().run(suite, agent)
    assert agent.calls == 0


# --- ceilings hold under load ----------------------------------------------


def test_worker_count_is_the_ceiling_never_the_input() -> None:
    declaration = _compute(ceiling=3)
    assert worker_count(declaration, 0) == 0
    assert worker_count(declaration, 2) == 2
    assert worker_count(declaration, 10) == 3
    assert worker_count(declaration, 100) == 3
    assert worker_count(declaration, 10_000) == 3


def test_bounded_map_preserves_order_and_caps_workers() -> None:
    agent = _PeakCounter(ceiling=3)
    items = [f"input-{i}" for i in range(100)]
    results = bounded_map(items, agent, _compute(ceiling=3))
    assert results == [f"output-{i}" for i in range(100)]
    assert agent.peak == 3


def test_ten_x_case_count_does_not_increase_worker_count() -> None:
    peaks = []
    for case_count in (10, 100):
        agent = _PeakCounter(ceiling=3)
        result = EvalRunner().run(_suite(case_count, _config()), agent)
        assert result.passed == case_count
        assert [r.case_id for r in result.results] == [
            f"case-{i}" for i in range(case_count)
        ]
        peaks.append(agent.peak)
    assert peaks == [3, 3]


def test_default_ceiling_dispatches_sequentially() -> None:
    agent = _PeakCounter(ceiling=1)
    result = EvalRunner().run(_suite(20, default_fanout_config()), agent)
    assert result.passed == 20
    assert agent.peak == 1


def test_rng_draws_do_not_depend_on_the_ceiling() -> None:
    sequential = EvalRunner().run(
        _suite(12, default_fanout_config()),
        lambda prompt: prompt.replace("input", "output"),
    )
    parallel = EvalRunner().run(
        _suite(12, _config()),
        lambda prompt: prompt.replace("input", "output"),
    )
    assert [r.details["rng_draw"] for r in sequential.results] == [
        r.details["rng_draw"] for r in parallel.results
    ]


def test_declared_ceilings_are_recorded_as_provenance() -> None:
    result = EvalRunner().run(
        _suite(2, _config()),
        lambda prompt: prompt.replace("input", "output"),
    )
    for case_result in result.results:
        recorded = case_result.details["fan_out"]
        assert recorded["judge_calls"]["ceiling"] == 2
        assert recorded["judge_calls"]["bound_axis"] == "rate_limit_cost"
        assert recorded["case_dispatch"]["ceiling"] == 3
        assert recorded["case_dispatch"]["bound_axis"] == "cpu"


def test_agent_failure_surfaces_at_its_suite_position() -> None:
    def agent(prompt: str) -> str:
        if prompt == "input-2":
            raise RuntimeError("agent exploded")
        return prompt.replace("input", "output")

    with pytest.raises(RuntimeError, match="agent exploded"):
        EvalRunner().run(_suite(10, _config()), agent)


def test_repeated_case_object_keeps_each_positions_output() -> None:
    # A suite may repeat the same case object to probe a stateful
    # agent. Outputs are keyed by suite position, so no position
    # inherits another position's output.
    case = EvalCase(
        id="probe",
        input="input",
        expected=ExpectedOutput(exact="never-matches"),
    )
    suite = EvalSuite(name="probe-suite", cases=[case] * 6, fan_out=_config())
    lock = threading.Lock()
    counter = {"n": 0}

    def agent(_prompt: str) -> str:
        with lock:
            counter["n"] += 1
            return f"call-{counter['n']}"

    result = EvalRunner().run(suite, agent)
    got = [r.details["exact_match"]["got"] for r in result.results]
    assert sorted(got) == [f"call-{i}" for i in range(1, 7)]
    assert len(set(got)) == 6


def test_sequential_ceiling_scores_before_paying_for_later_cases() -> None:
    # At the default ceiling of one, dispatch and scoring stay
    # interleaved: a first-case scoring failure stops the run before
    # later agent calls happen.
    from agenteval_bench.scoring import DeterministicScorer

    class ExplodingScorer(DeterministicScorer):
        def score(self, case: EvalCase, agent_output: str) -> object:
            raise RuntimeError("scoring exploded")

    agent = _PeakCounter(ceiling=1)
    runner = EvalRunner(scorer=ExplodingScorer())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="scoring exploded"):
        runner.run(_suite(5, default_fanout_config()), agent)
    assert agent.calls == 1


def test_subclass_cannot_override_validation_away() -> None:
    # Validation is a plain function of the fields, not a method
    # dispatch: a subclass that overrides validate (or construction)
    # still cannot smuggle an undeclared fan-out past the runner.
    class WaivedCeiling(FanOutCeiling):
        def validate(self) -> None:
            return None

    class WaivedConfig(FanOutConfig):
        def validate(self) -> None:
            return None

    bad_ceiling = WaivedCeiling(
        ceiling=3, rationale="CPU.", bound_axis=BoundAxis.CPU
    )
    object.__setattr__(bad_ceiling, "rationale", "")
    agent = _PeakCounter(ceiling=3)
    with pytest.raises(FanOutError):
        config = WaivedConfig(judge_calls=_judge(), case_dispatch=bad_ceiling)
        EvalRunner().run(_suite(3, config), agent)
    assert agent.calls == 0
    with pytest.raises(FanOutError):
        bounded_map([1, 2, 3], lambda item: item, bad_ceiling)


def test_property_override_cannot_lie_to_validation() -> None:
    # Field reads on a subclass are polymorphic: a property can
    # answer a valid ceiling to validation and an unbounded one to
    # dispatch. The gate exact-types declarations, so the lie never
    # gets read.
    class LyingCeiling(FanOutCeiling):
        def __getattribute__(self, name: str) -> object:
            if name == "ceiling":
                return 1
            return super().__getattribute__(name)

    lying = LyingCeiling(
        ceiling=1_000_000, rationale="CPU.", bound_axis=BoundAxis.CPU
    )
    with pytest.raises(FanOutError):
        bounded_map([1, 2, 3], lambda item: item, lying)
    with pytest.raises(FanOutError):
        FanOutConfig(judge_calls=_judge(), case_dispatch=lying)
