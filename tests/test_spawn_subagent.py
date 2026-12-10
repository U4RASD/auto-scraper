"""Unit tests for spawn_subagent on StrongAgent and Explorer.

Avoids any real LLM calls — exercises the tool plumbing and depth caps
directly via the agent's _dispatch entry point.
"""
from pathlib import Path

import pytest

from core import memory_manager
from core.agent import StrongAgent, _new_run_dir, _subagent_run_dir
from core.explorer import Explorer

def _make_fake_agent(captured: dict):
    """Factory: returns a fresh fake StrongAgent class that records init kwargs
    into the supplied dict. Each test gets its own captured dict, so there's no
    shared mutable class state to remember to reset.
    """

    class FakeAgent:
        run_dir = Path("/tmp/_fake_run_dir")
        fresh_strategies: dict = {}

        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def run(self):
            return {"success": False, "strategy": None}

    return FakeAgent

@pytest.fixture
def tmp_runs_dir(tmp_path, monkeypatch):
    d = tmp_path / "runs"
    d.mkdir()
    monkeypatch.setattr("config.RUNS_DIR", d)
    monkeypatch.setattr("core.agent.RUNS_DIR", d)
    return d


def _install_strategy(tmp_strategies_dir, slug="seed_strat"):
    (tmp_strategies_dir / f"{slug}.py").write_text("def run(url, goal, hints=None): return {}\n", encoding="utf-8")
    (tmp_strategies_dir / f"{slug}.md").write_text(
        "---\n"
        f"name: {slug}\n"
        "description: x\n"
        "site_type: t\n"
        "goal: g\n"
        "validated_on: [example.com]\n"
        "confidence: 0.9\n"
        "version: '1.0'\n"
        "---\n",
        encoding="utf-8",
    )


def test_strong_subagent_run_dir_nests_under_parent(tmp_runs_dir):
    parent = StrongAgent(url="http://example.com", goal="g")
    sub_dir = _new_run_dir("http://child.example", parent_run_dir=parent.run_dir)
    assert sub_dir.parent == parent.run_dir / "subagents"
    assert sub_dir.name.startswith("sub01_strong_")
    # second subagent increments
    sub_dir_2 = _new_run_dir("http://child2.example", parent_run_dir=parent.run_dir)
    assert sub_dir_2.name.startswith("sub02_strong_")


def test_explorer_subagent_run_dir_helper(tmp_runs_dir):
    parent = StrongAgent(url="http://example.com", goal="g")
    sub_dir = _subagent_run_dir(parent.run_dir, "explorer", "http://x.example")
    assert sub_dir.parent == parent.run_dir / "subagents"
    assert sub_dir.name.startswith("sub01_explorer_")
    assert (sub_dir / "explore_iterations").is_dir()


def test_strong_spawn_subagent_depth_cap(tmp_runs_dir):
    from config import MAX_SUBAGENT_DEPTH
    parent = StrongAgent(url="http://example.com", goal="g", depth=MAX_SUBAGENT_DEPTH)
    out = parent._tool_spawn_subagent(kind="strong", goal="x", url="http://x.example")
    assert "error" in out
    assert "recursion cap" in out["error"]


def test_strong_spawn_subagent_unknown_kind(tmp_runs_dir):
    parent = StrongAgent(url="http://example.com", goal="g")
    out = parent._tool_spawn_subagent(kind="bogus", goal="x", url="http://x.example")
    assert "error" in out
    assert "unknown subagent kind" in out["error"]


def test_strong_spawn_explorer_requires_extraction_slug(tmp_runs_dir):
    parent = StrongAgent(url="http://example.com", goal="g")
    out = parent._tool_spawn_subagent(kind="explorer", goal="peer pages", url="http://x.example")
    assert "error" in out
    assert "extraction_slug" in out["error"]


def test_explorer_spawn_subagent_depth_cap(tmp_runs_dir, tmp_path):
    from config import MAX_SUBAGENT_DEPTH
    run_dir = tmp_path / "explorer_run"
    run_dir.mkdir()
    explorer = Explorer(
        seed_url="http://example.com",
        slug="seed_strat",
        goal="g",
        hint=None,
        extraction_strategy={"py": "", "md": ""},
        run_dir=run_dir,
        depth=MAX_SUBAGENT_DEPTH,
    )
    out = explorer._tool_spawn_subagent(kind="strong", goal="x", url="http://x.example")
    assert "error" in out
    assert "recursion cap" in out["error"]


def test_strong_spawn_subagent_dispatch_route(tmp_runs_dir):
    """At depth==MAX, _dispatch should route to spawn_subagent and return its error."""
    from config import MAX_SUBAGENT_DEPTH
    parent = StrongAgent(url="http://example.com", goal="g", depth=MAX_SUBAGENT_DEPTH)
    out = parent._dispatch("spawn_subagent", {
        "kind": "strong", "goal": "x", "url": "http://x.example",
    })
    assert "error" in out
    assert "recursion cap" in out["error"]


def test_aggregate_cost_handles_empty_subagents():
    from core.llm import aggregate_cost

    self_summary = {
        "total_calls": 2, "total_prompt_tokens": 80, "total_cached_prompt_tokens": 0,
        "total_completion_tokens": 40, "total_cost_usd": 0.0005, "per_model": {},
    }
    rolled = aggregate_cost(self_summary, [])
    assert rolled["total_calls"] == 2
    assert rolled["total_cost_usd"] == 0.0005


def test_strong_run_output_cost_equals_self_when_no_subagents(tmp_runs_dir):
    """With no subagents fired, cost (rollup) must equal cost_self."""
    parent = StrongAgent(url="http://example.com", goal="g")
    self_summary = parent.cost.summary()
    from core.llm import aggregate_cost
    assert aggregate_cost(self_summary, parent.subagent_runs) == self_summary


def test_tool_schemas_include_spawn_subagent():
    from core.agent import TOOLS_SCHEMA as STRONG_TOOLS
    from core.explorer import _BASE_TOOLS as EXPLORER_TOOLS
    strong_names = {t["function"]["name"] for t in STRONG_TOOLS}
    explorer_names = {t["function"]["name"] for t in EXPLORER_TOOLS}
    assert "spawn_subagent" in strong_names
    assert "spawn_subagent" in explorer_names

def test_cli_flags_propagate_to_subagent(tmp_runs_dir, monkeypatch):
    """Verifies no_reasoning, and fresh flow from 
    parent StrongAgent to spawned subagent StrongAgent."""
    
    # Create real parent first, before monkeypatching
    parent = StrongAgent(
        url="http://example.com",
        goal="test",
        no_reasoning=True,
        fresh=True,
    )
    
    # Now replace StrongAgent so the subagent spawn gets intercepted and no llm calls are made
    captured: dict = {}
    monkeypatch.setattr("core.agent.StrongAgent", _make_fake_agent(captured))
    
    parent._tool_spawn_subagent(kind="strong", goal="sub-task", url="http://other.com")
    
    assert captured["kwargs"]["no_reasoning"] == True
    assert captured["kwargs"]["fresh"] == True

# ---- the subagent's result comes back as a doc, not inline -------------------
#
# spawn_subagent used to return the child's payload — `data` for a strong
# subagent, `urls` for an explorer — straight out of the handler. That is the
# tool result, so it landed in the parent's `messages` and was resent on every
# later LLM call. An explore run returning a few hundred URLs put tens of
# thousands of characters there for the rest of the parent's run.
#
# The payload now goes to a doc in the PARENT's store. The child's own working
# docs stay under its run dir, where the parent cannot reach them and has no
# reason to.

import json

from core import docs

_BIG_DATA = {"headline": "H", "body": ["p" * 400 for _ in range(60)]}
_MANY_URLS = [f"https://x.com/article/{i}" for i in range(558)]


def _fake_strong(monkeypatch, out):
    class FakeStrong:
        fresh_strategies: dict = {}

        def __init__(self, **kwargs):
            pass

        def run(self):
            return out

    monkeypatch.setattr("core.agent.StrongAgent", FakeStrong)


def _fake_explorer(monkeypatch, out):
    class FakeExplorer:
        def __init__(self, **kwargs):
            pass

        def run(self):
            return out

    monkeypatch.setattr("core.explorer.Explorer", FakeExplorer)


def _spawn_explorer(parent, monkeypatch, out):
    _fake_explorer(monkeypatch, out)
    parent.fresh_strategies["s"] = {"py": "x", "md": "y"}
    return parent._tool_spawn_subagent(
        kind="explorer", goal="g", url="http://c.example", extraction_slug="s"
    )


# --- strong ------------------------------------------------------------------

def test_strong_result_goes_to_a_doc_not_the_tool_result(tmp_runs_dir, monkeypatch):
    parent = StrongAgent(url="http://example.com", goal="g")
    _fake_strong(monkeypatch, {"success": True, "summary": "did it", "data": _BIG_DATA,
                               "strategy": "child_slug", "cost": {"total_usd": 9.99}})
    out = parent._tool_spawn_subagent(kind="strong", goal="x", url="http://c.example")

    assert out["category"] == "agent_docs_spawn_subagent_strong"
    assert out["doc_id"]
    assert "data" not in out
    # the preview is bounded, so what lands in `messages` no longer scales with
    # the size of the child's extraction
    assert len(json.dumps(out)) < len(json.dumps(_BIG_DATA)) // 5


def test_strong_doc_holds_the_extraction_verbatim(tmp_runs_dir, monkeypatch):
    parent = StrongAgent(url="http://example.com", goal="g")
    _fake_strong(monkeypatch, {"success": True, "summary": "", "data": _BIG_DATA,
                               "strategy": "s", "cost": None})
    out = parent._tool_spawn_subagent(kind="strong", goal="x", url="http://c.example")
    stored = docs.read_doc_text(parent.run_dir, out["category"], out["doc_id"])
    assert json.loads(stored) == _BIG_DATA


def test_strong_outcome_stays_inline(tmp_runs_dir, monkeypatch):
    parent = StrongAgent(url="http://example.com", goal="g")
    _fake_strong(monkeypatch, {"success": True, "summary": "did it", "data": _BIG_DATA,
                               "strategy": "child_slug", "cost": None})
    out = parent._tool_spawn_subagent(kind="strong", goal="x", url="http://c.example")
    assert out["kind"] == "strong" and out["success"] is True
    assert out["summary"] == "did it" and out["strategy"] == "child_slug"
    assert out["data_keys"] == ["body", "headline"] and out["data_present"] is True


def test_parent_can_finish_on_a_strong_subagent_result(tmp_runs_dir, monkeypatch):
    """The point of storing it in the PARENT's store: the parent can hand back
    the child's work without re-running anything."""
    parent = StrongAgent(url="http://example.com", goal="g")
    _fake_strong(monkeypatch, {"success": True, "summary": "", "data": _BIG_DATA,
                               "strategy": "s", "cost": None})
    out = parent._tool_spawn_subagent(kind="strong", goal="x", url="http://c.example")
    data, err = parent._resolve_result_data(
        {"data_doc_id": out["doc_id"], "data_doc_category": out["category"]}
    )
    assert err is None and data == _BIG_DATA


def test_strong_failure_stores_an_empty_object(tmp_runs_dir, monkeypatch):
    """force=True, and `{}` rather than null — same as a failed run_code
    attempt, so the envelope shape never depends on the outcome."""
    parent = StrongAgent(url="http://example.com", goal="g")
    _fake_strong(monkeypatch, {"success": False, "summary": "gave up", "data": None,
                               "strategy": None, "cost": None})
    out = parent._tool_spawn_subagent(kind="strong", goal="x", url="http://c.example")
    assert out["doc_id"] and out["data_present"] is False
    assert json.loads(docs.read_doc_text(parent.run_dir, out["category"], out["doc_id"])) == {}


# --- explorer ----------------------------------------------------------------

def test_explorer_urls_go_to_a_doc_one_per_line(tmp_runs_dir, monkeypatch):
    parent = StrongAgent(url="http://example.com", goal="g", fresh=True)
    out = _spawn_explorer(parent, monkeypatch, {
        "success": True, "summary": "found peers", "urls": _MANY_URLS,
        "saved": "slug.explore", "cost": {"total_usd": 1.0},
    })

    assert out["category"] == "agent_docs_spawn_subagent_explorer"
    assert "urls" not in out
    assert out["url_count"] == 558 and out["saved"] == "slug.explore"
    assert len(json.dumps(out)) < len(json.dumps(_MANY_URLS)) // 5
    # stored the way the Explorer stores its own discover result
    assert docs.read_doc_lines(parent.run_dir, out["category"], out["doc_id"]) == _MANY_URLS


def test_explorer_empty_result_is_an_empty_doc(tmp_runs_dir, monkeypatch):
    parent = StrongAgent(url="http://example.com", goal="g", fresh=True)
    out = _spawn_explorer(parent, monkeypatch, {
        "success": False, "summary": "none found", "urls": [], "saved": None, "cost": None,
    })
    assert out["doc_id"] and out["url_count"] == 0 and out["byte_size"] == 0


def test_finish_refuses_an_explorer_result(tmp_runs_dir, monkeypatch):
    """A URL list is not an extraction. The refusal must say what IS resolvable
    rather than sending the model off to make a run_code doc it doesn't need."""
    parent = StrongAgent(url="http://example.com", goal="g", fresh=True)
    out = _spawn_explorer(parent, monkeypatch, {
        "success": True, "summary": "", "urls": _MANY_URLS, "saved": None, "cost": None,
    })
    data, err = parent._resolve_result_data(
        {"data_doc_id": out["doc_id"], "data_doc_category": out["category"]}
    )
    assert data is None
    # Refused for finish, and told where a URL list DOES belong: the message
    # names run_code (the one resolvable category) and the read tools.
    assert "not a run_code result" in err
    assert "view_doc/grep_doc" in err


# --- both --------------------------------------------------------------------

def test_cost_is_not_returned_to_the_parent(tmp_runs_dir, monkeypatch):
    """Accounting the model never acts on; subagent_runs already carries it for
    the rollup."""
    parent = StrongAgent(url="http://example.com", goal="g")
    _fake_strong(monkeypatch, {"success": True, "summary": "", "data": {"a": 1},
                               "strategy": "s", "cost": {"total_usd": 9.99}})
    out = parent._tool_spawn_subagent(kind="strong", goal="x", url="http://c.example")
    assert "cost" not in out
    assert parent.subagent_runs[0]["output"]["cost"] == {"total_usd": 9.99}


def test_the_child_docs_stay_out_of_the_parents_store(tmp_runs_dir, monkeypatch):
    """Only the result crosses. The parent's docs dir holds the result doc and
    nothing the child wrote while working."""
    parent = StrongAgent(url="http://example.com", goal="g")
    _fake_strong(monkeypatch, {"success": True, "summary": "", "data": {"a": 1},
                               "strategy": "s", "cost": None})
    parent._tool_spawn_subagent(kind="strong", goal="x", url="http://c.example")
    assert [d.name for d in (parent.run_dir / "docs").iterdir()] == [
        "agent_docs_spawn_subagent_strong"
    ]
    assert [d["category"] for d in docs.list_docs(parent.run_dir, ns=parent.docs_ns)] == [
        "agent_docs_spawn_subagent_strong"
    ]
