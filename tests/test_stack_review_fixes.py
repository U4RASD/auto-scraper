"""Regression tests for router, agent loop, fresh-mode, and subagent edge cases.

Covers:
- Router no_match with a null reason must not crash Router.run (TypeError on
  `"malformed" in None`).
- Valid-JSON-but-non-dict tool arguments must be fed back to the model as a
  recoverable tool error, not crash the agent loop before dispatch.
- Fresh mode keeps saved strategies in memory: last_saved_slug is set, the
  strategy is readable within the run, nothing is written to disk, and the
  explorer spawn path uses the in-memory copy.
- spawn_subagent kind='explorer' forwards no_reasoning/fresh to the Explorer.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core import memory_manager
from core.agent import StrongAgent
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


# ---- Router: null no_match reason -------------------------------------------


def test_router_no_match_null_reason_does_not_crash(tmp_strategies_dir):
    """`{"reason": null}` used to reach `"malformed" in None` → TypeError."""
    _install_strategy(tmp_strategies_dir)
    router = Router(url="http://example.com/foo", goal="g")
    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=[_tc("call_nm", "no_match", '{"reason": null}')]
                )
            )
        ]
    )

    with patch("core.router.chat", return_value=fake_response):
        slugs, reason = router._select_candidates()
        assert slugs == []
        assert reason == "no_match"

        out = router.run()

    assert out["success"] is False
    assert out["router_reason"] == "no_match"


# ---- Agent loop: non-dict tool args ------------------------------------------


def test_strong_agent_loop_recovers_from_non_dict_tool_args(
    tmp_runs_dir, tmp_strategies_dir
):
    """Valid JSON that isn't an object (double-encoded args) must be recoverable."""
    agent = StrongAgent(url="http://example.com/foo", goal="g")

    # A genuine success references a run_code result doc — finish reads the data
    # back from it rather than the model retyping the extraction.
    from config import AGENT_DOCS_NS
    from core.docs import handle_doc
    env = handle_doc(json.dumps({"status": "ok", "data": {"ok": 1}}), {}, "run_code",
                     agent.run_dir, ns=AGENT_DOCS_NS, force=True)

    responses = [
        _agent_msg([_tc("call_bad", "fetch_url", '"{\\"url\\": \\"double-encoded\\"}"')]),
        _agent_msg([
            _tc(
                "call_finish",
                "finish",
                json.dumps({"success": True, "summary": "done",
                            "data_doc_id": env["doc_id"],
                            "data_doc_category": env["category"]}),
            )
        ]),
    ]

    captured_messages: list[list[dict]] = []

    def fake_chat(client, *, model, messages, tools, tool_choice, tracker):
        captured_messages.append(list(messages))
        return responses.pop(0)

    with patch("core.agent.chat", side_effect=fake_chat):
        out = agent.run()

    assert out["success"] is True

    tool_msgs = [
        m for m in captured_messages[1]
        if isinstance(m, dict) and m.get("role") == "tool"
    ]
    bad_tool_msg = next(
        (m for m in tool_msgs if m.get("tool_call_id") == "call_bad"), None
    )
    assert bad_tool_msg is not None, "expected tool-message for non-dict call_bad"
    body = json.loads(bad_tool_msg["content"])
    assert "error" in body
    assert "JSON object" in body["exception"]


# ---- Fresh mode: in-memory strategies ----------------------------------------


def test_fresh_save_strategy_kept_in_memory_not_on_disk(
    tmp_runs_dir, tmp_strategies_dir
):
    agent = StrongAgent(url="http://example.com", goal="g", fresh=True)
    code = "def run(url, goal, hints=None): return {'status': 'ok', 'data': {'x': 1}}\n"

    out = agent._tool_save_strategy("my_slug", code, "---\nname: my_slug\n---\n")

    assert out["saved"] is None
    assert agent.last_saved_slug == "my_slug"
    assert agent.fresh_strategies["my_slug"]["py"] == code
    # nothing persisted to the strategy store
    assert list(tmp_strategies_dir.iterdir()) == []
    # and the strategy is readable within the run
    got = agent._tool_read_strategy("my_slug")
    assert got["py"] == code
    # but unknown slugs still come back empty-handed
    missing = agent._tool_read_strategy("other_slug")
    assert "note" in missing


def test_fresh_explorer_spawn_uses_in_memory_strategy_and_forwards_flags(
    tmp_runs_dir, tmp_strategies_dir, monkeypatch
):
    captured: dict = {}

    class FakeExplorer:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def run(self):
            return {"success": True, "summary": "", "urls": [], "saved": None, "cost": None}

    monkeypatch.setattr("core.explorer.Explorer", FakeExplorer)

    agent = StrongAgent(url="http://example.com", goal="g", fresh=True, no_reasoning=True)
    code = "def run(url, goal, hints=None): return {}\n"
    agent._tool_save_strategy("my_slug", code, "md-card")

    out = agent._tool_spawn_subagent(
        kind="explorer", goal="g", url="http://x.example", extraction_slug="my_slug"
    )

    assert "error" not in out
    kw = captured["kwargs"]
    assert kw["extraction_strategy"] == {"py": code, "md": "md-card"}
    assert kw["no_reasoning"] is True
    assert kw["fresh"] is True

    # a slug that was never saved during this fresh run is refused, not read from disk
    _install_strategy(tmp_strategies_dir, slug="on_disk_slug")
    denied = agent._tool_spawn_subagent(
        kind="explorer", goal="g", url="http://x.example", extraction_slug="on_disk_slug"
    )
    assert "error" in denied
    assert "fresh mode" in denied["error"]


def test_explorer_spawn_forwards_flags_from_disk(
    tmp_runs_dir, tmp_strategies_dir, monkeypatch
):
    _install_strategy(tmp_strategies_dir, slug="seed_strat")
    captured: dict = {}

    class FakeExplorer:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def run(self):
            return {"success": True, "summary": "", "urls": [], "saved": None, "cost": None}

    monkeypatch.setattr("core.explorer.Explorer", FakeExplorer)

    agent = StrongAgent(url="http://example.com", goal="g", no_reasoning=True)
    out = agent._tool_spawn_subagent(
        kind="explorer", goal="g", url="http://x.example", extraction_slug="seed_strat"
    )

    assert "error" not in out
    assert captured["kwargs"]["no_reasoning"] is True
    assert captured["kwargs"]["fresh"] is False
