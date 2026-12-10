"""Regression tests for bugs found in the 2026-06 review pass.

Each test pins a specific defect that was fixed so it can't silently come back.
Covers pure helpers plus a few monkeypatched integration points (no Docker /
OpenRouter required).
"""
import pytest

import main
from core import memory_manager, sandbox, url_utils, validator
from core import explore_router as er
from core import router as r


# --- validator: bool must not equal int (True == 1 in plain Python) ---

def test_validator_bool_not_equal_int():
    assert validator._eq(True, True) is True
    assert validator._eq(1, True) is False
    assert validator._eq(0, False) is False
    assert validator.compare_to_truth({"flag": 1}, {"flag": True})["match"] is False
    # string normalization still works
    assert validator._eq("Foo  Bar", "foo bar") is True


# --- url_utils: scheme-less seed must still isolate the domain ---

def test_filter_explore_urls_scheme_less_seed_isolates_domain():
    kept, stats = url_utils.filter_explore_urls(
        ["https://example.com/a", "https://evil.com/b"],
        "example.com/seed",  # no scheme
    )
    assert kept == ["https://example.com/a"]
    assert stats["dropped_off_domain"] == 1


# --- sandbox: result parse picks the last JSON object, ignores junk/non-dict ---

def test_parse_runner_output_robust():
    assert sandbox._parse_runner_output(
        'noise on fd1\n{"status":"ok","result":{}}\n\n'
    ) == {"status": "ok", "result": {}}
    # no JSON object anywhere -> None (caller maps to container_error)
    assert sandbox._parse_runner_output("[1,2,3]\nplain text") is None
    assert sandbox._parse_runner_output("") is None


# --- memory_manager: LLM-controlled slug can't escape STRATEGIES_DIR ---

@pytest.mark.parametrize("bad", ["../../evil", "a/b", "foo.bar", "", "UP", "-x"])
def test_save_strategy_rejects_unsafe_slug(tmp_strategies_dir, bad):
    with pytest.raises(ValueError):
        memory_manager.save_strategy(bad, "code", "---\nname: x\n---\n")
    # nothing escaped onto the host
    assert not (tmp_strategies_dir.parent / "evil.py").exists()


def test_save_strategy_accepts_normal_slug(tmp_strategies_dir):
    memory_manager.save_strategy(
        "shopify_product-2", "def run(u,g,hints=None): return {}", "---\nname: x\n---\n"
    )
    assert (tmp_strategies_dir / "shopify_product-2.py").exists()


# --- main._run_one_cached: status=ok but empty data is NOT a pass ---

def test_run_one_cached_empty_data_is_failure(monkeypatch):
    monkeypatch.setattr(
        "main.run_strategy",
        lambda *a, **k: {"status": "ok", "result": {"status": "ok", "data": {}}},
    )
    res = main._run_one_cached("s", "http://x", "g", None)
    assert res["passed"] is False
    assert res["reason"] == "empty_data"
    assert res["data"] is None


def test_run_one_cached_with_data_passes(monkeypatch):
    monkeypatch.setattr(
        "main.run_strategy",
        lambda *a, **k: {"status": "ok", "result": {"status": "ok", "data": {"x": 1}}},
    )
    res = main._run_one_cached("s", "http://x", "g", None)
    assert res["passed"] is True
    assert res["data"] == {"x": 1}


# --- router: a null / non-list `slugs` value must not crash ---

class _FakeFn:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _FakeTC:
    def __init__(self, name, arguments):
        self.function = _FakeFn(name, arguments)


class _FakeResp:
    def __init__(self, name, arguments):
        msg = type("M", (), {"tool_calls": [_FakeTC(name, arguments)]})()
        self.choices = [type("C", (), {"message": msg})()]


def _install_extraction_strategy(slug="s1"):
    memory_manager.save_strategy(
        slug,
        "def run(u,g,hints=None): return {}",
        "---\n"
        f"name: {slug}\ndescription: x\nsite_type: t\ngoal: g\n"
        "validated_on: [example.com]\nconfidence: 0.5\nversion: '1.0'\n---\n",
    )


@pytest.mark.parametrize("arguments", ['{"slugs": null, "reasoning": "x"}',
                                       '{"slugs": "shopify_product"}'])
def test_router_select_candidates_non_list_slugs(tmp_strategies_dir, monkeypatch, arguments):
    _install_extraction_strategy()
    monkeypatch.setattr(
        "core.router.chat",
        lambda *a, **k: _FakeResp("select_candidates", arguments),
    )
    rt = r.Router(url="http://example.com", goal="g")
    slugs, reason = rt._select_candidates()
    assert slugs == []
    assert "non-list" in reason


# --- explore_router: a non-list discover() `urls` value must not iterate chars ---

def test_explore_router_non_list_urls(tmp_strategies_dir, monkeypatch):
    slug = "s1"
    _install_extraction_strategy(slug)
    memory_manager.save_explore_strategy(
        slug, "def discover(s,h=None): return {}",
        "---\n"
        f"name: {slug}.explore\ndescription: x\nsite_type: t\ntarget_page_type: p\n"
        "method: m\nvalidated_on: [example.com]\nconfidence: 0.5\nversion: '1.0'\n---\n",
    )
    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda *a, **k: {"status": "ok", "result": {"status": "ok", "urls": "http://example.com/a"}},
    )
    monkeypatch.setattr(
        "core.explore_router.run_strategy",
        lambda *a, **k: {"status": "ok", "result": {"status": "ok", "data": {"x": 1}}},
    )
    monkeypatch.setattr("core.semantic_judge.judge", lambda *a, **k: (True, "ok"))
    out = er.ExploreRouter(slug=slug, seed_url="http://example.com", goal="g").run()
    # the single string is coerced to one URL, not iterated character-by-character
    assert out["filter_stats"]["input"] == 1
    assert out["urls"] == ["http://example.com/a"]
