"""Review fix #2: an ExploreRouter miss's spend (Tier-0 judge calls, selector,
Tier-1 candidate validation) must be merged into the explore-stage cost that
_run_explore returns — not silently dropped."""
import pytest

import main


def _summary(calls, cost, model="m"):
    return {
        "total_calls": calls, "total_prompt_tokens": 0,
        "total_cached_prompt_tokens": 0, "total_completion_tokens": 0,
        "total_cost_usd": cost,
        "per_model": {model: {"calls": calls, "prompt_tokens": 0,
                              "cached_prompt_tokens": 0, "completion_tokens": 0,
                              "cost_usd": cost}},
    }


def test_run_explore_merges_router_cost_on_miss(tmp_path, monkeypatch):
    router_cost = _summary(3, 0.002, model="moderate")
    explorer_cost = _summary(5, 0.010, model="strong")

    class FakeExploreRouter:
        def __init__(self, **kwargs):
            pass

        def run(self):
            return {"success": False, "via": "explore_router",
                    "reason": "all_attempts_failed", "slug": "s",
                    "attempts": [{"slug": "s", "outcome": "broken",
                                  "reason": "sandbox_error: timeout",
                                  "speculative": False, "pass_rate": 0.0,
                                  "sample_results": [], "filter_stats": None,
                                  "urls": [], "notes": None}],
                    "selector_reason": "explore catalog is empty (after excluding already-tried slug)",
                    "cost": router_cost}

    captured = {}

    class FakeExplorer:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def run(self):
            return {"success": True, "urls": [], "cost": explorer_cost}

    monkeypatch.setattr(main, "ExploreRouter", FakeExploreRouter)
    monkeypatch.setattr(main, "Explorer", FakeExplorer)
    monkeypatch.setattr(main.memory_manager, "read_strategy", lambda slug: {"py": "P", "md": "M"})

    out, cost = main._run_explore(
        slug="s", seed_url="http://x", goal="g", hint=None,
        skip_cache=False, run_dir=str(tmp_path / "rd"),
    )
    assert out["success"] is True
    # The miss's router spend is merged in, per-model buckets preserved.
    assert cost["total_calls"] == 3 + 5
    assert cost["total_cost_usd"] == pytest.approx(0.012)
    assert cost["per_model"]["moderate"]["calls"] == 3
    assert cost["per_model"]["strong"]["calls"] == 5
    # The trail was threaded into the Explorer (escalation contract).
    assert captured["kwargs"]["prior_explore_attempts"][0]["outcome"] == "broken"


def test_run_explore_router_hit_cost_passthrough(tmp_path, monkeypatch):
    """On a hit, the router's own summary is the explore-stage cost (v1
    behavior, unchanged) and the Explorer is never constructed."""
    router_cost = _summary(2, 0.001, model="moderate")

    class FakeExploreRouter:
        def __init__(self, **kwargs):
            pass

        def run(self):
            return {"success": True, "slug": "s", "explore_slug": "s",
                    "urls": ["http://x/a"], "sample_validated": ["http://x/a"],
                    "sample_results": [], "notes": None, "filter_stats": {},
                    "attempts": [], "selector_reason": None, "cost": router_cost}

    monkeypatch.setattr(main, "ExploreRouter", FakeExploreRouter)
    monkeypatch.setattr(
        main, "Explorer",
        lambda **kw: pytest.fail("Explorer must not be constructed on a router hit"),
    )

    out, cost = main._run_explore(
        slug="s", seed_url="http://x", goal="g", hint=None,
        skip_cache=False, run_dir=str(tmp_path / "rd"),
    )
    assert out["success"] is True
    assert cost == router_cost
