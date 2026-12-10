"""Tests for aggregate_cost: each node's cost_self counted exactly once.

These tests exercise the contract that `aggregate_cost` reads `cost_self`
from each subagent output (never `cost`, which is the already-rolled total
over the child's descendants — using it would double-count grandchildren).
"""
import pytest

from core.llm import aggregate_cost, merge_summaries


def _summary(calls: int, prompt: int, completion: int, cost: float, model: str = "m") -> dict:
    return {
        "total_calls": calls,
        "total_prompt_tokens": prompt,
        "total_cached_prompt_tokens": 0,
        "total_completion_tokens": completion,
        "total_cost_usd": cost,
        "per_model": {
            model: {
                "calls": calls,
                "prompt_tokens": prompt,
                "cached_prompt_tokens": 0,
                "completion_tokens": completion,
                "cost_usd": cost,
            }
        },
    }


def test_aggregate_cost_two_level_tree_counts_each_node_once():
    """A grandchild's cost must appear exactly once in the parent rollup,
    not twice (which is what reading child['cost'] then recursing would do).
    """
    parent_self = _summary(calls=1, prompt=100, completion=50, cost=0.001, model="parent")
    child_self = _summary(calls=2, prompt=200, completion=80, cost=0.002, model="child")
    grandchild_self = _summary(calls=4, prompt=400, completion=160, cost=0.004, model="gchild")

    # The child's already-rolled `cost` is parent's-eye-view of its subtree:
    # cost == merge(child_self, grandchild_self). If aggregate_cost wrongly
    # reads `cost`, then recurses into subagents, the grandchild gets summed
    # twice. The bug-fixed version must read `cost_self` instead.
    child_rolled = merge_summaries(child_self, grandchild_self)

    subagent_runs = [
        {
            "output": {
                "cost": child_rolled,           # rolled (parent must NOT read this)
                "cost_self": child_self,        # the canonical self-only cost
                "subagents": [
                    {
                        "output": {
                            "cost": grandchild_self,
                            "cost_self": grandchild_self,
                            "subagents": [],
                        }
                    }
                ],
            }
        }
    ]

    rolled = aggregate_cost(parent_self, subagent_runs)
    expected = merge_summaries(parent_self, child_self, grandchild_self)
    assert rolled == expected
    # Sanity-check the totals — each node counted once:
    assert rolled["total_calls"] == 1 + 2 + 4
    assert rolled["total_prompt_tokens"] == 100 + 200 + 400
    assert rolled["total_completion_tokens"] == 50 + 80 + 160
    assert rolled["total_cost_usd"] == pytest.approx(0.001 + 0.002 + 0.004, abs=1e-9)
    # Per-model bucketing preserved:
    assert rolled["per_model"]["parent"]["calls"] == 1
    assert rolled["per_model"]["child"]["calls"] == 2
    assert rolled["per_model"]["gchild"]["calls"] == 4


def test_aggregate_cost_three_level_tree_no_exponential_double_count():
    """Three levels: a great-grandchild would be counted 4x under the bug."""
    p_self = _summary(1, 10, 5, 0.0001, "p")
    c_self = _summary(1, 10, 5, 0.0001, "c")
    g_self = _summary(1, 10, 5, 0.0001, "g")
    gg_self = _summary(1, 10, 5, 0.0001, "gg")

    g_rolled = merge_summaries(g_self, gg_self)
    c_rolled = merge_summaries(c_self, g_rolled)

    subagent_runs = [
        {
            "output": {
                "cost": c_rolled,
                "cost_self": c_self,
                "subagents": [
                    {
                        "output": {
                            "cost": g_rolled,
                            "cost_self": g_self,
                            "subagents": [
                                {
                                    "output": {
                                        "cost": gg_self,
                                        "cost_self": gg_self,
                                        "subagents": [],
                                    }
                                }
                            ],
                        }
                    }
                ],
            }
        }
    ]

    rolled = aggregate_cost(p_self, subagent_runs)
    # 4 nodes, each contributing 1 call — must be 4 (not 7 or higher).
    assert rolled["total_calls"] == 4
    assert rolled["total_cost_usd"] == pytest.approx(0.0004, abs=1e-9)


def test_aggregate_cost_missing_cost_self_falls_back_to_empty(capsys):
    """Old runs (pre-fix) without cost_self should not crash; they contribute
    nothing rather than double-counting via cost. A warning is emitted to
    stderr so future "forgot to write the field" bugs are not silent."""
    parent_self = _summary(1, 10, 5, 0.001, "p")
    legacy_child = {
        "output": {
            # No cost_self — emulate a stale persisted output.
            "cost": _summary(99, 999, 999, 9.999, "stale"),
            "subagents": [],
        }
    }
    rolled = aggregate_cost(parent_self, [legacy_child])
    captured = capsys.readouterr()
    assert "missing 'cost_self'" in captured.err
    # The legacy `cost` field is deliberately ignored — only parent counted.
    assert rolled["total_calls"] == 1
    assert rolled["total_cost_usd"] == 0.001
