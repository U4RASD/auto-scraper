"""Regression tests for the adversarial-review fix pass (second pass).

Pins the fixes for:
- finish-branch non-dict tool args in both loops (A1)
- Explorer len() on unsized discover urls (A2)
- Router non-dict args + non-string/null reasons (A3)
- fresh sample_extract running in-memory strategy code (A4)
- fresh subagent strategy visibility in the parent (A5)
- main.py fresh plumbing: run_code override, code= passthrough, Router gate,
  extraction= override (B2)
- --no-reasoning hypothesis-rule stripping (B5)
- error logs promoted to WARNING (B6)
"""
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner

import main
from core.agent import StrongAgent
from core.explorer import Explorer
from core.router import Router


@pytest.fixture
def tmp_runs_dir(tmp_path, monkeypatch):
    d = tmp_path / "runs"
    d.mkdir()
    monkeypatch.setattr("config.RUNS_DIR", d)
    monkeypatch.setattr("core.agent.RUNS_DIR", d)
    return d


def _install_strategy(tmp_strategies_dir, slug="seed_strat"):
    (tmp_strategies_dir / f"{slug}.py").write_text(
        "def run(url, goal, hints=None): return {}\n", encoding="utf-8"
    )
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


def _tc(call_id: str, name: str, raw_args: str):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=raw_args),
    )


def _agent_msg(tool_calls):
    msg = SimpleNamespace(
        content="",
        tool_calls=tool_calls,
        model_dump=lambda exclude_none=False: {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ],
        },
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _make_explorer(tmp_path, **kwargs):
    run_dir = tmp_path / "explorer_run"
    run_dir.mkdir(exist_ok=True)
    defaults = dict(
        seed_url="http://example.com",
        slug="seed_strat",
        goal="g",
        hint=None,
        extraction_strategy={"py": "", "md": ""},
        run_dir=run_dir,
    )
    defaults.update(kwargs)
    return Explorer(**defaults)


# ---- A1: finish-branch non-dict args (both loops) -----------------------------


def test_strong_agent_finish_non_dict_args_recovers(tmp_runs_dir, tmp_strategies_dir):
    agent = StrongAgent(url="http://example.com/foo", goal="g")
    # A genuine success references a run_code result doc (finish reads the data
    # back from it — the model passes a pointer, not the payload). Seed one so
    # the recovery finish resolves to real data.
    from config import AGENT_DOCS_NS
    from core.docs import handle_doc
    env = handle_doc(json.dumps({"status": "ok", "data": {"ok": 1}}), {}, "run_code",
                     agent.run_dir, ns=AGENT_DOCS_NS, force=True)
    responses = [
        _agent_msg([_tc("call_bad", "finish", '"all done"')]),
        _agent_msg([
            _tc("call_ok", "finish",
                json.dumps({"success": True, "summary": "done",
                            "data_doc_id": env["doc_id"],
                            "data_doc_category": env["category"]})),
        ]),
    ]
    with patch("core.agent.chat", side_effect=lambda *a, **k: responses.pop(0)):
        out = agent.run()
    assert out["success"] is True
    assert (agent.run_dir / "output.json").exists()


def test_explorer_finish_non_dict_args_recovers(tmp_runs_dir, tmp_path):
    explorer = _make_explorer(tmp_path)
    # A genuine success references a discover_result doc (finish reads URLs back
    # from it — the model passes a pointer, not an inline list). Seed one so the
    # recovery finish resolves to real URLs.
    from config import EXPLORER_DOCS_NS
    from core.docs import handle_doc
    env = handle_doc("http://example.com/a\nhttp://example.com/b",
                     {}, "discover_result", explorer.run_dir,
                     ns=EXPLORER_DOCS_NS, force=True)
    responses = [
        _agent_msg([_tc("call_bad", "finish", '["http://example.com/a"]')]),
        _agent_msg([
            _tc("call_ok", "finish",
                json.dumps({"success": True, "summary": "done",
                            "urls_doc_id": env["doc_id"],
                            "urls_doc_category": env["category"]})),
        ]),
    ]
    with patch("core.explorer.chat", side_effect=lambda *a, **k: responses.pop(0)):
        out = explorer.run()
    assert out["success"] is True
    assert out["urls"] == ["http://example.com/a", "http://example.com/b"]
    assert (explorer.run_dir / "explore_output.json").exists()


def test_explorer_loop_recovers_from_non_dict_generic_tool_args(tmp_runs_dir, tmp_path):
    """Pins the Explorer copy of the generic-tool guard (previously untested)."""
    explorer = _make_explorer(tmp_path)
    from config import EXPLORER_DOCS_NS
    from core.docs import handle_doc
    env = handle_doc("http://example.com/a",
                     {}, "discover_result", explorer.run_dir,
                     ns=EXPLORER_DOCS_NS, force=True)
    responses = [
        _agent_msg([_tc("call_bad", "fetch_url", '"{\\"url\\": \\"double-encoded\\"}"')]),
        _agent_msg([
            _tc("call_ok", "finish",
                json.dumps({"success": True, "summary": "done",
                            "urls_doc_id": env["doc_id"],
                            "urls_doc_category": env["category"]})),
        ]),
    ]
    with patch("core.explorer.chat", side_effect=lambda *a, **k: responses.pop(0)):
        out = explorer.run()
    assert out["success"] is True


# ---- A2 + B3: len() guards on model-controlled values -------------------------


def test_explorer_announce_discover_no_crash(tmp_runs_dir, tmp_path, caplog):
    explorer = _make_explorer(tmp_path)
    with caplog.at_level(logging.DEBUG):
        explorer._announce_tool_result(
            "run_discover_code", {},
            {"status": "ok", "url_count": 42, "doc_id": "abc123"},
        )
        explorer._announce_tool_result(
            "run_discover_code", {}, {"status": "timeout"},
        )
    assert "42" in caplog.text


def test_agent_announce_unsized_data_no_crash(tmp_runs_dir, tmp_strategies_dir, caplog, monkeypatch):
    """A strategy's `data` is freeform: it can be an int, a float, a list, or
    something with no length at all. Handling it must never crash.

    Every shape is driven through the handler and the announce here — a crash
    would take out the tool call, not just one debug message.

    What each shape MEANS changed when the doc started holding `data` alone.
    `data` must be an object, so a non-dict is now a named contract violation
    rather than a described shape: the model is told which type it returned, in
    the same turn, instead of finding out at the router. The shape description
    itself is still exercised, directly, below.
    """
    agent = StrongAgent(url="http://example.com", goal="g")
    with caplog.at_level(logging.DEBUG):
        for data in (42, 3.14, True, [1, 2], {"x": 1}, None, "abc"):
            monkeypatch.setattr(
                "core.agent.run_code",
                lambda _d=data, **kw: {
                    "status": "ok", "result": {"status": "ok", "data": _d},
                    "logs": "", "exit_code": 0, "logs_empty": True, "stderr_bytes": 0,
                },
            )
            env = agent._tool_run_code("def run(url, goal, hints=None): ...")
            agent._announce_tool_result("run_code", {}, env)
    # the object case is the only one that describes keys
    assert "keys=['x']" in caplog.text
    assert "data is empty" in caplog.text        # the None case
    # every non-object names its own type, so the model can fix the return
    for type_name in ("int", "float", "bool", "list", "str"):
        assert f"returned {type_name}" in caplog.text


def test_describe_data_handles_freeform_shapes(tmp_runs_dir, tmp_strategies_dir):
    """_describe_data now only ever sees a dict from _tool_run_code, since the
    handler coerces before describing. Its other branches stay tested here so a
    future caller passing something unsized still gets a description, not a
    TypeError from len()."""
    from core.agent import _describe_data

    assert _describe_data({"b": 1, "a": 2}) == ["a", "b"]
    assert _describe_data(None) is None
    for unsized in (42, 3.14, True):
        assert _describe_data(unsized) == [str(unsized)]
    assert _describe_data([1, 2, 3]) == ["3 items"]


# ---- A3: Router non-dict args and null/non-string reasons ---------------------


def _router_response(name, raw_args):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        tool_calls=[_tc("call_r", name, raw_args)]
    ))])


@pytest.mark.parametrize("raw_args,expect_fragment", [
    ('"nope"', "malformed"),
    ('["a"]', "malformed"),
    ("42", "malformed"),
])
def test_router_non_dict_args_graceful(tmp_strategies_dir, raw_args, expect_fragment):
    _install_strategy(tmp_strategies_dir)
    router = Router(url="http://example.com/foo", goal="g")
    with patch("core.router.chat", return_value=_router_response("select_candidates", raw_args)):
        slugs, reason = router._select_candidates()
        assert slugs == []
        assert expect_fragment in reason
        out = router.run()  # must not raise on '"malformed" in reasoning'
    assert out["success"] is False


@pytest.mark.parametrize("name,raw_args,expected_reason", [
    ("no_match", '{"reason": null}', "no_match"),
    ("no_match", '{"reason": 5}', "5"),
    ("select_candidates", '{"slugs": [], "reasoning": null}', ""),
    ("select_candidates", '{"slugs": [42, null], "reasoning": null}', ""),
])
def test_router_null_and_non_string_reasons(tmp_strategies_dir, name, raw_args, expected_reason):
    _install_strategy(tmp_strategies_dir)
    router = Router(url="http://example.com/foo", goal="g")
    with patch("core.router.chat", return_value=_router_response(name, raw_args)):
        slugs, reason = router._select_candidates()
        assert slugs == []
        assert reason == expected_reason
        out = router.run()  # reason is always a str now; no TypeError
    assert out["success"] is False


# ---- A4: fresh sample_extract runs in-memory code ------------------------------


def test_fresh_sample_extract_runs_in_memory_code(tmp_runs_dir, tmp_path, monkeypatch):
    explorer = _make_explorer(
        tmp_path, fresh=True,
        extraction_strategy={"py": "def run(url, goal, hints=None): return {}", "md": "m"},
    )
    calls = {}

    def fake_run_code(code, url, goal, hints=None):
        calls["code"] = code
        return {"status": "ok"}

    monkeypatch.setattr("core.explorer.run_code", fake_run_code)
    monkeypatch.setattr(
        "core.explorer.run_strategy",
        lambda *a, **k: pytest.fail("fresh sample_extract must not read the disk store"),
    )
    out = explorer._tool_sample_extract("http://example.com/a")
    assert out == {"status": "ok"}
    assert calls["code"].startswith("def run")


def test_fresh_sample_extract_without_code_returns_not_found(tmp_runs_dir, tmp_path):
    explorer = _make_explorer(tmp_path, fresh=True, extraction_strategy={"py": None, "md": None})
    out = explorer._tool_sample_extract("http://example.com/a")
    assert out["status"] == "not_found"
    assert "fresh mode" in out["note"]


def test_non_fresh_sample_extract_uses_disk_strategy(tmp_runs_dir, tmp_path, monkeypatch):
    explorer = _make_explorer(tmp_path, fresh=False)
    calls = {}

    def fake_run_strategy(slug, url, goal, hints=None):
        calls["slug"] = slug
        return {"status": "ok"}

    monkeypatch.setattr("core.explorer.run_strategy", fake_run_strategy)
    out = explorer._tool_sample_extract("http://example.com/a")
    assert out == {"status": "ok"}
    assert calls["slug"] == "seed_strat"


# ---- A5: fresh subagent saves visible to parent --------------------------------


def test_fresh_subagent_saves_visible_to_parent(tmp_runs_dir, tmp_strategies_dir, monkeypatch):
    class FakeSubAgent:
        run_dir = Path("/tmp/_fake_run_dir")
        fresh_strategies = {"sub_slug": {"py": "code", "md": "card"}}

        def __init__(self, **kwargs):
            pass

        def run(self):
            return {"success": True, "summary": "", "data": None,
                    "strategy": "sub_slug", "cost": None}

    monkeypatch.setattr("core.agent.StrongAgent", FakeSubAgent)
    parent = StrongAgent(url="http://example.com", goal="g", fresh=True)
    parent._tool_spawn_subagent(kind="strong", goal="x", url="http://x.example")
    assert parent.fresh_strategies["sub_slug"] == {"py": "code", "md": "card"}

    # and the parent can now spawn an explorer for the subagent's slug
    captured = {}

    class FakeExplorer:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def run(self):
            return {"success": True, "summary": "", "urls": [], "saved": None, "cost": None}

    monkeypatch.setattr("core.explorer.Explorer", FakeExplorer)
    out = parent._tool_spawn_subagent(
        kind="explorer", goal="g", url="http://x.example", extraction_slug="sub_slug"
    )
    assert "error" not in out
    assert captured["kwargs"]["extraction_strategy"] == {"py": "code", "md": "card"}


# ---- B4: Explorer fresh sub-spawn restriction -----------------------------------


def test_explorer_fresh_sub_spawn_serves_own_slug_from_memory(tmp_runs_dir, tmp_path, monkeypatch):
    explorer = _make_explorer(
        tmp_path, fresh=True, extraction_strategy={"py": "CODE", "md": "MD"},
    )
    monkeypatch.setattr(
        "core.explorer.memory_manager.read_strategy",
        lambda slug: pytest.fail("fresh sub-spawn must not read the disk store"),
    )
    captured = {}

    class FakeExplorer:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def run(self):
            return {"success": True, "summary": "", "urls": [], "saved": None, "cost": None}

    monkeypatch.setattr("core.explorer.Explorer", FakeExplorer)

    out = explorer._tool_spawn_subagent(
        kind="explorer", goal="g", url="http://x.example", extraction_slug="seed_strat"
    )
    assert "error" not in out
    assert captured["kwargs"]["extraction_strategy"] == {"py": "CODE", "md": "MD"}

    denied = explorer._tool_spawn_subagent(
        kind="explorer", goal="g", url="http://x.example", extraction_slug="other_slug"
    )
    assert "error" in denied
    assert "fresh mode" in denied["error"]


# ---- B2: main.py fresh plumbing --------------------------------------------------


def test_run_one_cached_code_override_uses_run_code(monkeypatch):
    calls = {}

    def fake_run_code(code, url, goal, hints=None):
        calls["code"] = code
        return {"status": "ok", "result": {"status": "ok", "data": {"t": "v"}}}

    monkeypatch.setattr(main, "run_code", fake_run_code)
    monkeypatch.setattr(
        main, "run_strategy",
        lambda *a, **k: pytest.fail("code= override must bypass run_strategy"),
    )
    r = main._run_one_cached("slug", "http://x", "g", None, code="THE CODE")
    assert r["passed"] is True
    assert calls["code"] == "THE CODE"


def test_run_batch_passes_code_through(monkeypatch):
    seen = []
    monkeypatch.setattr(
        main, "_run_one_cached",
        lambda slug, url, goal, hints, code=None: seen.append(code) or
        {"url": url, "passed": True, "data": {}, "reason": None},
    )
    main._run_batch("slug", ["http://a", "http://b"], "g", None, code="C")
    assert seen == ["C", "C"]


def test_run_explore_extraction_override_skips_disk(tmp_path, monkeypatch):
    captured = {}

    class FakeExplorer:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def run(self):
            return {"success": True, "urls": [], "cost": {"total_cost_usd": 0.0}}

    monkeypatch.setattr(main, "Explorer", FakeExplorer)
    monkeypatch.setattr(
        main.memory_manager, "read_strategy",
        lambda slug: pytest.fail("extraction= override must skip the disk read"),
    )
    out, _cost = main._run_explore(
        slug="s", seed_url="http://x", goal="g", hint=None,
        skip_cache=False, run_dir=str(tmp_path / "rd"),
        no_reasoning=False, fresh=True, extraction={"py": "P", "md": "M"},
    )
    assert out["success"] is True
    assert captured["kwargs"]["extraction_strategy"] == {"py": "P", "md": "M"}
    assert captured["kwargs"]["fresh"] is True


def test_cli_fresh_skips_router(tmp_strategies_dir, tmp_path, monkeypatch):
    """--fresh must not construct the Router even when strategies exist."""
    _install_strategy(tmp_strategies_dir)
    router_constructed = []

    class FakeRouter:
        def __init__(self, **kwargs):
            router_constructed.append(True)

        def run(self):
            return {"success": False, "attempts": [], "router_reason": "", "cost": None}

    class FakeAgent:
        run_dir = tmp_path / "fake_run"
        fresh_strategies = {"s": {"py": "P", "md": "M"}}

        def __init__(self, **kwargs):
            pass

        def run(self):
            return {"success": True, "strategy": "s", "data": {}, "summary": "",
                    "cost": {"total_cost_usd": 0.0, "total_calls": 0,
                             "total_prompt_tokens": 0, "total_completion_tokens": 0}}

    monkeypatch.setattr(main, "Router", FakeRouter)
    monkeypatch.setattr(main, "StrongAgent", FakeAgent)

    runner = CliRunner()
    res_fresh = runner.invoke(main.main, ["http://x", "--goal", "g", "--fresh"])
    assert res_fresh.exit_code == 0, res_fresh.output
    assert router_constructed == []

    res_normal = runner.invoke(main.main, ["http://x", "--goal", "g"])
    assert res_normal.exit_code == 0, res_normal.output
    assert router_constructed == [True]


# ---- B5: --no-reasoning strips the hypothesis prompt rule -------------------------


def test_hypothesis_rule_gated_on_no_reasoning(tmp_runs_dir, tmp_strategies_dir):
    with_rule = StrongAgent(url="http://example.com", goal="g")._build_messages()[0]["content"]
    without_rule = StrongAgent(
        url="http://example.com", goal="g", no_reasoning=True
    )._build_messages()[0]["content"]
    assert "Before each tool call, write ONE line" in with_rule
    assert "Before each tool call, write ONE line" not in without_rule


# ---- B6: failure diagnostics log at WARNING ---------------------------------------


def _warning_records(caplog):
    return [r for r in caplog.records if r.levelno == logging.WARNING]


def test_agent_error_logs_at_warning(tmp_runs_dir, tmp_strategies_dir, caplog):
    agent = StrongAgent(url="http://example.com", goal="g")
    with caplog.at_level(logging.DEBUG):
        agent._announce_tool_result("fetch_url", {}, {"error": "boom"})
        agent._announce_tool_result("run_code", {}, {"status": "timeout", "result": None})
    warnings = _warning_records(caplog)
    assert any("boom" in r.message for r in warnings)
    assert any("sandbox: timeout" in r.message for r in warnings)


def test_explorer_error_logs_at_warning(tmp_runs_dir, tmp_path, caplog):
    explorer = _make_explorer(tmp_path)
    with caplog.at_level(logging.DEBUG):
        explorer._announce_tool_result("fetch_url", {}, {"error": "boom"})
        explorer._announce_tool_result(
            "run_discover_code", {}, {"status": "timeout", "result": None}
        )
    warnings = _warning_records(caplog)
    assert any("boom" in r.message for r in warnings)
    assert any("sandbox: timeout" in r.message for r in warnings)


def test_explore_router_errors_log_at_warning(monkeypatch, caplog):
    from core.explore_router import ExploreRouter

    monkeypatch.setattr(
        "core.explore_router.memory_manager.has_explore_strategy", lambda slug: True
    )
    monkeypatch.setattr(
        "core.explore_router.memory_manager.update_explore_card",
        lambda slug, confidence_delta: None,
    )
    # v2: keep Tier 1 out of this test — no real catalog, no real LLM call.
    monkeypatch.setattr(
        "core.explore_router.memory_manager.list_explore_strategies", lambda: []
    )
    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda slug, url, hints: {"status": "timeout"},
    )
    with caplog.at_level(logging.DEBUG):
        out = ExploreRouter(slug="s", seed_url="http://x", goal="g").run()
    assert out["reason"] == "all_attempts_failed"
    assert out["attempts"][0]["reason"] == "sandbox_error: timeout"
    assert any(
        "sandbox error" in r.message for r in _warning_records(caplog)
    )

    caplog.clear()
    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda slug, url, hints: {"status": "ok", "result": {"status": "error", "reason": "nope"}},
    )
    with caplog.at_level(logging.DEBUG):
        out = ExploreRouter(slug="s", seed_url="http://x", goal="g").run()
    assert out["attempts"][0]["reason"].startswith("discover_returned_error")
    assert any(
        "discover returned error" in r.message for r in _warning_records(caplog)
    )
