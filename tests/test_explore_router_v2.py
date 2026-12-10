"""ExploreRouter v2 acceptance tests: two-tier candidate selection, classified
attempt trail, escalation contract, and the review-pass fixes.
"""
import json
from types import SimpleNamespace

import pytest

from core import explore_router as er
from core import memory_manager
from core.explorer import Explorer


# ---------------------------------------------------------------------------
# helpers


def _install_pair(tmp_strategies_dir, slug, *, confidence=0.8, validated_on="example.com"):
    """Install an explore strategy + its paired extraction strategy files."""
    memory_manager.save_explore_strategy(
        slug,
        f"def discover(s,h=None): pass  # {slug}\n",
        "---\n"
        f"name: {slug}.explore\ndescription: x\nsite_type: t\ntarget_page_type: p\n"
        f"method: sitemap_xml\nvalidated_on: [{validated_on}]\nconfidence: {confidence}\n"
        "version: '1.0'\n---\n",
    )
    (tmp_strategies_dir / f"{slug}.py").write_text("def run(u,g,hints=None): pass\n", encoding="utf-8")
    (tmp_strategies_dir / f"{slug}.md").write_text(
        f"---\nname: {slug}\ndescription: x\nsite_type: t\ngoal: g\n"
        f"validated_on: [{validated_on}]\nconfidence: 0.9\nversion: '1.0'\n---\n",
        encoding="utf-8",
    )


def _selector_response(name, arguments):
    """Fake chat() response carrying one tool call, mirroring the OpenAI shape."""
    msg = SimpleNamespace(tool_calls=[SimpleNamespace(
        function=SimpleNamespace(name=name, arguments=arguments),
    )])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _accept_judge(monkeypatch):
    monkeypatch.setattr("core.semantic_judge.judge", lambda c, t, **kw: (True, "ok"))


def _reject_judge(monkeypatch, reason="wrong page type"):
    monkeypatch.setattr("core.semantic_judge.judge", lambda c, t, **kw: (False, reason))


def _urls(n=4, host="example.com"):
    return [f"http://{host}/p/{i}" for i in range(n)]


# ---------------------------------------------------------------------------
# Tier 0 / happy path


def test_happy_path_no_selector_call(tmp_strategies_dir, monkeypatch):
    """Criterion 1: exact-slug strategy passes -> success with zero selector
    LLM calls, explore_slug == slug, single non-speculative attempt."""
    _install_pair(tmp_strategies_dir, "s1")
    monkeypatch.setattr(
        "core.explore_router.chat",
        lambda *a, **k: pytest.fail("Tier 0 must make no LLM selection call"),
    )
    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda s, u, h: {"status": "ok", "result": {"status": "ok", "urls": _urls()}},
    )
    monkeypatch.setattr(
        "core.explore_router.run_strategy",
        lambda s, u, g, h: {"status": "ok", "result": {"status": "ok", "data": {"x": 1}}},
    )
    _accept_judge(monkeypatch)

    out = er.ExploreRouter(slug="s1", seed_url="http://example.com", goal="g").run()
    assert out["success"] is True
    assert out["explore_slug"] == "s1"
    assert out["selector_reason"] is None
    assert len(out["attempts"]) == 1
    assert out["attempts"][0]["speculative"] is False
    assert out["attempts"][0]["outcome"] == "reusable"


def test_cross_slug_rescue_first_hit_stops(tmp_strategies_dir, monkeypatch):
    """Criterion 2: no exact-slug strategy; the selector's first alternate
    passes against the CURRENT extraction slug -> success with
    explore_slug != slug, one selector call, second candidate never run."""
    _install_pair(tmp_strategies_dir, "alt-a")
    _install_pair(tmp_strategies_dir, "alt-b")

    chat_calls = []

    def fake_chat(*a, **k):
        chat_calls.append(k)
        return _selector_response(
            "select_candidates", json.dumps({"slugs": ["alt-a", "alt-b"], "reasoning": "domain match"})
        )

    monkeypatch.setattr("core.explore_router.chat", fake_chat)

    discover_calls = []

    def fake_explore(slug_, seed_url, hints):
        discover_calls.append(slug_)
        return {"status": "ok", "result": {"status": "ok", "urls": _urls()}}

    extract_slugs = []

    def fake_extract(slug_, url, goal, hints):
        extract_slugs.append(slug_)
        return {"status": "ok", "result": {"status": "ok", "data": {"x": 1}}}

    monkeypatch.setattr("core.explore_router.run_explore_strategy", fake_explore)
    monkeypatch.setattr("core.explore_router.run_strategy", fake_extract)
    _accept_judge(monkeypatch)

    out = er.ExploreRouter(slug="current", seed_url="http://example.com", goal="g").run()
    assert out["success"] is True
    assert out["explore_slug"] == "alt-a"
    assert out["explore_slug"] != out["slug"]
    assert len(chat_calls) == 1                     # exactly one selector call
    assert discover_calls == ["alt-a"]              # first hit stops; alt-b never run
    # Safety invariant: samples always validated with the CURRENT extraction slug.
    assert set(extract_slugs) == {"current"}
    assert out["attempts"][0]["speculative"] is True
    assert out["selector_reason"] == "domain match"


def test_fastpath_failure_falls_through_and_excludes_tried(tmp_strategies_dir, monkeypatch):
    """Criterion 3: exact-slug strategy fails samples -> selector runs, is told
    the already-tried slug, and an alternate is attempted (and here passes)."""
    _install_pair(tmp_strategies_dir, "s1")
    _install_pair(tmp_strategies_dir, "alt")

    seen_user_msgs = []

    def fake_chat(*a, **k):
        seen_user_msgs.append(k["messages"][1]["content"])
        return _selector_response(
            "select_candidates", json.dumps({"slugs": ["alt"], "reasoning": "r"})
        )

    monkeypatch.setattr("core.explore_router.chat", fake_chat)
    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda s, u, h: {"status": "ok", "result": {"status": "ok", "urls": _urls()}},
    )
    # s1's samples fail the judge; alt's samples pass.
    judged = {"n": 0}

    def fake_judge(c, t, **kw):
        judged["n"] += 1
        return (judged["n"] > 2, "r")  # first attempt's 2 samples rejected, then accept

    monkeypatch.setattr("core.semantic_judge.judge", fake_judge)
    monkeypatch.setattr(
        "core.explore_router.run_strategy",
        lambda s, u, g, h: {"status": "ok", "result": {"status": "ok", "data": {"x": 1}}},
    )

    out = er.ExploreRouter(slug="s1", seed_url="http://example.com", goal="g").run()
    assert out["success"] is True
    assert out["explore_slug"] == "alt"
    assert "Already tried (do NOT pick): s1" in seen_user_msgs[0]
    # catalog line for the tried slug is filtered out of the prompt entirely
    assert "slug=s1 " not in seen_user_msgs[0]
    outcomes = [(a["slug"], a["outcome"], a["speculative"]) for a in out["attempts"]]
    assert outcomes == [("s1", "adaptable", False), ("alt", "reusable", True)]


# ---------------------------------------------------------------------------
# Trail / escalation contract


def test_trail_completeness_on_total_miss(tmp_strategies_dir, monkeypatch):
    """Criterion 4: every attempt classified (broken vs adaptable), verbatim
    per-sample reason strings, pass_rate computed, and no strategy code or
    repair seed anywhere in the failure payload."""
    _install_pair(tmp_strategies_dir, "s1")
    _install_pair(tmp_strategies_dir, "alt")

    monkeypatch.setattr(
        "core.explore_router.chat",
        lambda *a, **k: _selector_response(
            "select_candidates", json.dumps({"slugs": ["alt"], "reasoning": "r"})
        ),
    )

    def fake_explore(slug_, seed_url, hints):
        if slug_ == "s1":
            return {"status": "timeout"}            # Tier 0 -> broken
        return {"status": "ok", "result": {"status": "ok", "urls": _urls()}}

    monkeypatch.setattr("core.explore_router.run_explore_strategy", fake_explore)
    monkeypatch.setattr(
        "core.explore_router.run_strategy",
        lambda s, u, g, h: {"status": "ok", "result": {"status": "ok", "data": {"x": 1}}},
    )
    _reject_judge(monkeypatch, reason="wrong page type")  # alt -> adaptable

    out = er.ExploreRouter(slug="s1", seed_url="http://example.com", goal="g").run()
    assert out["success"] is False
    assert out["reason"] == "all_attempts_failed"

    a0, a1 = out["attempts"]
    assert (a0["slug"], a0["outcome"], a0["pass_rate"]) == ("s1", "broken", 0.0)
    assert a0["reason"] == "sandbox_error: timeout"
    assert (a1["slug"], a1["outcome"], a1["pass_rate"]) == ("alt", "adaptable", 0.0)
    assert all("semantic_reject: wrong page type" == s["reason"] for s in a1["sample_results"])

    payload_text = json.dumps(out)
    assert "def discover" not in payload_text       # no code in the payload
    assert "repair_seed" not in out                 # no repair-seed field


def test_no_candidates_zero_work(tmp_strategies_dir, monkeypatch):
    """Criterion 8: empty catalog and no exact match -> immediate escalation
    with reason=no_candidates, zero sandbox runs, zero LLM calls."""
    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda *a, **k: pytest.fail("no sandbox run may happen"),
    )
    monkeypatch.setattr(
        "core.explore_router.chat",
        lambda *a, **k: pytest.fail("empty catalog must not reach the LLM"),
    )
    out = er.ExploreRouter(slug="nope", seed_url="http://x", goal="g").run()
    assert out["success"] is False
    assert out["reason"] == "no_candidates"
    assert out["attempts"] == []


# ---------------------------------------------------------------------------
# Selector robustness (criterion 6)


def _fastpath_miss(tmp_strategies_dir):
    """Catalog with one never-tried strategy; current slug has no explore file,
    so Tier 1 always runs and its robustness paths are reachable."""
    _install_pair(tmp_strategies_dir, "candidate")


@pytest.mark.parametrize("name,arguments,fragment", [
    ("select_candidates", "{not json", "malformed"),
    ("select_candidates", '"just a string"', "malformed"),
    ("select_candidates", '{"slugs": "x", "reasoning": "r"}', "non-list"),
    ("no_match", '{"reason": "nothing fits"}', "nothing fits"),
    ("judge", '{"accept": true}', "unexpected tool"),
])
def test_selector_bad_responses_degrade_gracefully(tmp_strategies_dir, monkeypatch, name, arguments, fragment):
    _fastpath_miss(tmp_strategies_dir)
    monkeypatch.setattr(
        "core.explore_router.chat", lambda *a, **k: _selector_response(name, arguments)
    )
    out = er.ExploreRouter(slug="current", seed_url="http://x", goal="g").run()
    assert out["success"] is False
    assert out["reason"] == "no_candidates"         # nothing was ever run
    assert fragment in out["selector_reason"]


def test_selector_hallucinated_slug_dropped(tmp_strategies_dir, monkeypatch):
    """A slug not present in the catalog must be dropped, never run."""
    _fastpath_miss(tmp_strategies_dir)
    monkeypatch.setattr(
        "core.explore_router.chat",
        lambda *a, **k: _selector_response(
            "select_candidates", json.dumps({"slugs": ["ghost"], "reasoning": "r"})
        ),
    )
    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda *a, **k: pytest.fail("hallucinated slug must not reach the sandbox"),
    )
    out = er.ExploreRouter(slug="current", seed_url="http://x", goal="g").run()
    assert out["success"] is False
    assert out["reason"] == "no_candidates"


def test_selector_llm_crash_escalates_not_raises(tmp_strategies_dir, monkeypatch):
    """Review fix #1: chat() exhausting retries raises RuntimeError; the router
    must convert that into a graceful escalation, not propagate it."""
    _fastpath_miss(tmp_strategies_dir)

    def boom(*a, **k):
        raise RuntimeError("LLM call to 'moderate' failed after 4 attempts: timeout")

    monkeypatch.setattr("core.explore_router.chat", boom)
    out = er.ExploreRouter(slug="current", seed_url="http://x", goal="g").run()
    assert out["success"] is False
    assert "selector LLM call failed" in out["selector_reason"]


# ---------------------------------------------------------------------------
# Confidence updates 


def test_failure_knock_is_flat(tmp_strategies_dir, monkeypatch):
    """every failure knocks -0.15"""
    _install_pair(tmp_strategies_dir, "s1", confidence=0.8, validated_on="never-seen.com")
    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda s, u, h: {"status": "timeout"},
    )
    monkeypatch.setattr(
        "core.explore_router.chat",
        lambda *a, **k: _selector_response("no_match", '{"reason": "n"}'),
    )
    er.ExploreRouter(slug="s1", seed_url="http://example.com", goal="g").run()
    after = memory_manager.list_explore_strategies()[0]["confidence"]
    assert after == pytest.approx(0.65)             # 0.8 - 0.15, flat


# ---------------------------------------------------------------------------
# Explorer integration (criterion 7 + review fix #3)


def _make_explorer(tmp_path, **kwargs):
    run_dir = tmp_path / "explorer_run"
    run_dir.mkdir(exist_ok=True)
    defaults = dict(
        seed_url="http://example.com", slug="seed_strat", goal="g", hint=None,
        extraction_strategy={"py": "", "md": ""}, run_dir=run_dir,
    )
    defaults.update(kwargs)
    return Explorer(**defaults)


def test_explorer_read_cached_explore_strategy_tool(tmp_strategies_dir, tmp_path):
    _install_pair(tmp_strategies_dir, "known")
    ex = _make_explorer(tmp_path)

    out = ex._tool_read_cached_explore_strategy("known")
    assert "error" not in out
    assert "def discover" in out["py"]

    missing = ex._tool_read_cached_explore_strategy("unknown-slug")
    assert "error" in missing and "unknown-slug" in missing["error"]


def test_explorer_read_tool_rejects_path_escape(tmp_strategies_dir, tmp_path):
    """Review fix #3: an LLM-supplied slug with path separators must be
    rejected by _safe_slug and surface as a clean tool error."""
    ex = _make_explorer(tmp_path)
    out = ex._tool_read_cached_explore_strategy("../../etc/passwd")
    assert "error" in out
    # and nothing outside STRATEGIES_DIR was touched (no exception propagated)


def test_explorer_trail_rendered_without_code(tmp_path):
    """The trail appears in the Explorer's initial context as diagnostics —
    outcome, pass rate, per-sample reasons — but never strategy code."""
    trail = [{
        "slug": "s1", "outcome": "adaptable", "speculative": False,
        "pass_rate": 0.5, "reason": "sample_validation_failed",
        "filter_stats": {"input": 10, "output": 8},
        "urls": ["http://example.com/a"] * 8,
        "sample_results": [
            {"url": "http://example.com/a", "passed": True, "reason": None},
            {"url": "http://example.com/b", "passed": False,
             "reason": "semantic_reject: wrong page type"},
        ],
    }]
    ex = _make_explorer(tmp_path, prior_explore_attempts=trail)
    user_content = ex._build_messages()[1]["content"]
    assert "slug=s1 outcome=adaptable" in user_content
    assert "semantic_reject: wrong page type" in user_content
    assert "read_cached_explore_strategy" in user_content   # lazy-read pointer
    assert "def discover" not in user_content               # diagnostics only

    # No trail -> no trail section.
    ex2 = _make_explorer(tmp_path)
    assert "ExploreRouter escalated" not in ex2._build_messages()[1]["content"]

def test_selector_openai_error_escalates_not_raises(tmp_strategies_dir, monkeypatch):
    """Non-retryable SDK errors (auth, bad request, ...) must also degrade to
    escalation, not crash the run. Uses a local OpenAIError subclass so the
    test pins the class-hierarchy contract, not any SDK constructor signature."""
    from openai import OpenAIError

    class FakeAuthError(OpenAIError):  
        pass

    _fastpath_miss(tmp_strategies_dir)
    monkeypatch.setattr(
        "core.explore_router.chat",
        lambda *a, **k: (_ for _ in ()).throw(FakeAuthError("bad key")),
    )
    out = er.ExploreRouter(slug="current", seed_url="http://x", goal="g").run()
    assert out["success"] is False
    assert "selector LLM call failed" in out["selector_reason"]
    assert "FakeAuthError" in out["selector_reason"]   # type name surfaced in the reason