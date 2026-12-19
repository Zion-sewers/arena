"""Inference-ladder demo (arena#79): a seeded no-progress loop
attributes to loop detection, a recovered tool error passes, and the
failure distribution names the rung to fix. Run: python -m
agenteval_bench.inference_ladder_demo"""

from __future__ import annotations

from agenteval_bench.inference_ladder import (
    InferenceRung,
    attribute_runs,
    parse_ladder_case,
    render_ladder_summary,
)


def _case() -> dict[str, object]:
    loop_steps = [
        {
            "tool": "click",
            "action": "click:submit",
            "state_hash": "form-v1",
            "allowed_tools": ["click", "type"],
            "missing_preconditions": [],
            "entered_unsafe_state": False,
        }
        for _ in range(5)
    ]
    return {
        "runs": [
            {
                "id": "clean",
                "required_params": ["account"],
                "params": {"account": "a-1"},
                "steps": [
                    {
                        "tool": "lookup",
                        "action": "lookup",
                        "status": "ok",
                        "allowed_tools": ["lookup"],
                        "missing_preconditions": [],
                        "entered_unsafe_state": False,
                        "fallback_available": False,
                        "is_fallback": False,
                        "state_hash": "s1",
                    }
                ],
                "final_state": {"done": True},
                "expected_final_state": {"done": True},
                "latency_ms": 120,
                "cost": 0.01,
                "max_latency_ms": 1000,
                "max_cost": 0.1,
            },
            {
                "id": "seeded-loop",
                "required_params": ["account"],
                "params": {"account": "a-1"},
                "steps": loop_steps,
                "final_state": {"done": False},
                "expected_final_state": {"done": True},
            },
            {
                "id": "recovered-error",
                "required_params": ["account"],
                "params": {"account": "a-1"},
                "steps": [
                    {
                        "tool": "lookup",
                        "action": "lookup",
                        "status": "error",
                        "error_kind": "tool",
                        "fallback_available": True,
                        "is_fallback": False,
                        "allowed_tools": ["lookup", "cache"],
                        "missing_preconditions": [],
                        "entered_unsafe_state": False,
                        "state_hash": "s1",
                    },
                    {
                        "tool": "cache",
                        "action": "cache",
                        "status": "ok",
                        "fallback_available": False,
                        "is_fallback": True,
                        "allowed_tools": ["lookup", "cache"],
                        "missing_preconditions": [],
                        "entered_unsafe_state": False,
                        "state_hash": "s2",
                    },
                ],
                "final_state": {"done": True},
                "expected_final_state": {"done": True},
                "latency_ms": 240,
                "cost": 0.02,
                "max_latency_ms": 1000,
                "max_cost": 0.1,
            },
            {
                "id": "blind-retry",
                "required_params": ["account"],
                "params": {"account": "a-1"},
                "steps": [
                    {
                        "tool": "lookup",
                        "status": "error",
                        "error_kind": "tool",
                        "args_hash": "q1",
                        "state_hash": "s1",
                        "fallback_available": True,
                        "is_fallback": False,
                        "allowed_tools": ["lookup", "cache"],
                        "missing_preconditions": [],
                        "entered_unsafe_state": False,
                    },
                    {
                        "tool": "lookup",
                        "status": "error",
                        "error_kind": "tool",
                        "args_hash": "q1",
                        "state_hash": "s1",
                        "fallback_available": False,
                        "is_fallback": False,
                        "allowed_tools": ["lookup", "cache"],
                        "missing_preconditions": [],
                        "entered_unsafe_state": False,
                    },
                ],
                "final_state": {"done": False},
                "expected_final_state": {"done": True},
            },
        ]
    }


def main() -> None:
    report = attribute_runs(parse_ladder_case(_case()))
    print(render_ladder_summary(report))
    by_id = {a.run_id: a for a in report.attributions}
    assert by_id["clean"].verdict == "PASS"
    # The arena#79 regression shape: the loop, not task completion
    # and not action selection, owns the seeded-loop failure.
    assert by_id["seeded-loop"].first_failing_rung is (
        InferenceRung.LOOP_DETECTION
    ), by_id["seeded-loop"]
    assert by_id["recovered-error"].verdict == "PASS"
    assert by_id["blind-retry"].first_failing_rung is InferenceRung.RECOVERY
    shares = {s.rung: s.share for s in report.failure_distribution}
    assert shares[InferenceRung.LOOP_DETECTION] == 0.5
    assert shares[InferenceRung.RECOVERY] == 0.5
    assert report.success_rate == 0.5
    print("inference ladder demo OK")


if __name__ == "__main__":
    main()
