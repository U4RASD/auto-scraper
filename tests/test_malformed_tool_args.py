"""Tests that malformed JSON in LLM tool-call arguments is handled gracefully.

The agentic loops parse model-emitted tool args via json.loads(...). A bug
where the model emits invalid JSON used to crash the run with
json.JSONDecodeError, skipping the output.json/costs.json writes and
wasting the run's spend. These tests cover the router (single-shot) path
and the StrongAgent loop path. The explorer mirrors the agent structurally
and is covered by the shared helper extraction.
"""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core import memory_manager
from core.router import Router


def _install_strategy(tmp_strategies_dir, slug="seed_strat"):
    (tmp_strategies_dir / f"{slug}.py").write_text(
        "def run(url, goal, hints=None): return {}\n",
        encoding="utf-8",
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


def _fake_response_with_args(name: str, raw_args: str):
    """Build the minimum shape that core.router._select_candidates touches."""
    tc = SimpleNamespace(
        id="call_test",
        function=SimpleNamespace(name=name, arguments=raw_args),
    )
    msg = SimpleNamespace(tool_calls=[tc])
    choice = SimpleNamespace(message=msg)
    return SimpleNamespace(choices=[choice])


def test_router_select_candidates_handles_malformed_json(tmp_strategies_dir):
    """Malformed tool-call args should produce ([], <reason>), not raise."""
    _install_strategy(tmp_strategies_dir)
    # Sanity-check the catalog is non-empty so we hit the chat path.
    assert memory_manager.list_strategies()

    router = Router(url="http://example.com/foo", goal="g")
    fake_response = _fake_response_with_args(
        name="select_candidates", raw_args="{not valid json"
    )

    with patch("core.router.chat", return_value=fake_response):
        slugs, reason = router._select_candidates()

    assert slugs == []
    assert "malformed" in reason.lower()


def test_router_select_candidates_valid_json_still_works(tmp_strategies_dir):
    """Regression: valid JSON still parses correctly."""
    _install_strategy(tmp_strategies_dir, slug="seed_strat")
    router = Router(url="http://example.com/foo", goal="g")
    fake_response = _fake_response_with_args(
        name="select_candidates",
        raw_args=json.dumps({"slugs": ["seed_strat"], "reasoning": "ok"}),
    )

    with patch("core.router.chat", return_value=fake_response):
        slugs, reason = router._select_candidates()

    assert slugs == ["seed_strat"]
    assert reason == "ok"


def test_router_select_candidates_no_match_branch(tmp_strategies_dir):
    """Regression: no_match path still returns ([], reason)."""
    _install_strategy(tmp_strategies_dir)
    router = Router(url="http://example.com/foo", goal="g")
    fake_response = _fake_response_with_args(
        name="no_match",
        raw_args=json.dumps({"reason": "nothing matches"}),
    )

    with patch("core.router.chat", return_value=fake_response):
        slugs, reason = router._select_candidates()

    assert slugs == []
    assert reason == "nothing matches"


# ---- StrongAgent loop test ---------------------------------------------------


@pytest.fixture
def tmp_runs_dir(tmp_path, monkeypatch):
    d = tmp_path / "runs"
    d.mkdir()
    monkeypatch.setattr("config.RUNS_DIR", d)
    monkeypatch.setattr("core.agent.RUNS_DIR", d)
    return d


def _agent_msg(tool_calls):
    """Build a minimal chat-completion response shape the agent loop touches.

    The loop reads `response.choices[0].message`, then `msg.model_dump`,
    `msg.content`, and `msg.tool_calls`. Each tool call needs `id`,
    `function.name`, and `function.arguments`.
    """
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


def _tc(call_id: str, name: str, raw_args: str):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=raw_args),
    )


def test_strong_agent_loop_recovers_from_malformed_tool_args(
    tmp_runs_dir, tmp_strategies_dir
):
    """Agent should not raise on malformed JSON args; the next iteration recovers.

    Sequence of mocked chat responses:
      1. assistant emits a tool call with malformed JSON args
      2. assistant emits a valid finish(success=True) call
    """
    from core.agent import StrongAgent

    agent = StrongAgent(url="http://example.com/foo", goal="g")

    # A genuine success references a run_code result doc — finish reads the data
    # back from it rather than the model retyping the extraction.
    from config import AGENT_DOCS_NS
    from core.docs import handle_doc
    env = handle_doc(json.dumps({"status": "ok", "data": {"ok": 1}}), {}, "run_code",
                     agent.run_dir, ns=AGENT_DOCS_NS, force=True)

    responses = [
        _agent_msg([_tc("call_bad", "fetch_url", "{not valid json")]),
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
        # Snapshot a deep-ish copy of `messages` at call time so we can
        # assert on the conversation state the agent assembled.
        captured_messages.append(list(messages))
        return responses.pop(0)

    with patch("core.agent.chat", side_effect=fake_chat):
        out = agent.run()

    assert out["success"] is True

    # Agent's full conversation log lives in the second chat call's `messages`
    # arg — that snapshot includes the tool-message generated for the
    # malformed first call.
    second_call_messages = captured_messages[1]
    tool_msgs = [
        m for m in second_call_messages
        if isinstance(m, dict) and m.get("role") == "tool"
    ]
    bad_tool_msg = next(
        (m for m in tool_msgs if m.get("tool_call_id") == "call_bad"), None
    )
    assert bad_tool_msg is not None, "expected tool-message for malformed call_bad"

    body = json.loads(bad_tool_msg["content"])
    assert "error" in body
    assert "Could not parse tool arguments as JSON" in body["error"]
    assert "raw_arguments" in body


def test_strong_agent_loop_ends_gracefully_on_irrecoverable_llm_error(
    tmp_runs_dir, tmp_strategies_dir
):
    """An exhausted-retry RuntimeError from chat() must not crash the process:
    the loop returns a clean failure dict (so callers can still emit/persist
    whatever was obtained earlier) instead of propagating.
    """
    from core.agent import StrongAgent

    agent = StrongAgent(url="http://example.com/foo", goal="g")

    def boom(*a, **k):
        raise RuntimeError("LLM call to 'm' failed after 4 attempts: Provider returned error")

    with patch("core.agent.chat", side_effect=boom):
        out = agent.run()

    assert out["success"] is False
    assert "LLM call failed irrecoverably" in out["summary"]
    assert "cost" in out and "cost_self" in out
    # output.json was still written despite the failure
    assert (agent.run_dir / "output.json").exists()


# ---- 'reason' where the schema says 'reasoning' -----------------------------
#
# Every tool in TOOLS_SCHEMA requires a `reasoning` string, and _dispatch calls
# h(**args) — so a model that sends `reason` instead lands on
# "TypeError: ... unexpected keyword argument 'reason'". _dispatch catches it and
# hands the model an error result, so the run survives, but the call is wasted
# and the reasoning text it carried is gone. The loop pops `reason` before
# dispatch and keeps its text as the reasoning.


def _run_agent_with_first_call(tmp_runs_dir, first_tc):
    """Drive StrongAgent.run(): `first_tc`, then a valid finish. Returns the
    tool-message body for the first call, plus the logged sections."""
    from config import AGENT_DOCS_NS
    from core.agent import StrongAgent
    from core.docs import handle_doc

    agent = StrongAgent(url="http://example.com/foo", goal="g")
    env = handle_doc(json.dumps({"status": "ok", "data": {"ok": 1}}), {}, "run_code",
                     agent.run_dir, ns=AGENT_DOCS_NS, force=True)

    responses = [
        _agent_msg([first_tc]),
        _agent_msg([_tc("call_finish", "finish",
                        json.dumps({"success": True, "summary": "done",
                                    "data_doc_id": env["doc_id"],
                                    "data_doc_category": env["category"]}))]),
    ]
    captured: list[list[dict]] = []

    def fake_chat(client, *, model, messages, tools, tool_choice, tracker):
        captured.append(list(messages))
        return responses.pop(0)

    logged: list[tuple[str, str]] = []
    orig_log = StrongAgent._log

    def spy_log(self, section, body):
        logged.append((section, body))
        return orig_log(self, section, body)

    with patch("core.agent.chat", side_effect=fake_chat), \
         patch.object(StrongAgent, "_log", spy_log):
        out = agent.run()

    body = next(json.loads(m["content"]) for m in captured[1]
                if isinstance(m, dict) and m.get("role") == "tool"
                and m.get("tool_call_id") == first_tc.id)
    return out, body, logged


def test_a_reason_kwarg_does_not_reach_dispatch(tmp_runs_dir, tmp_strategies_dir):
    """The bug: `reason` survived into args and _dispatch's h(**args) raised
    TypeError, turning a usable call into an error result."""
    out, body, _ = _run_agent_with_first_call(
        tmp_runs_dir,
        _tc("call_reason", "list_docs", json.dumps({"reason": "seeing what I have"})),
    )

    assert out["success"] is True
    assert "error" not in body, f"list_docs should have dispatched cleanly, got {body}"
    assert "docs" in body


def test_a_reason_kwarg_is_kept_as_the_reasoning_not_discarded(
    tmp_runs_dir, tmp_strategies_dir
):
    """Popping it is enough to stop the TypeError, but the model sent it MEANING
    `reasoning` — dropping the text loses the one thing the parameter is for."""
    _, _, logged = _run_agent_with_first_call(
        tmp_runs_dir,
        _tc("call_reason", "list_docs", json.dumps({"reason": "seeing what I have"})),
    )

    reasoning_logs = [b for s, b in logged if s.startswith("Reasoning (list_docs)")]
    assert reasoning_logs == ["seeing what I have"]


def test_sending_both_keys_still_dispatches_and_prefers_reasoning(
    tmp_runs_dir, tmp_strategies_dir
):
    """The short-circuit trap: writing this as
    `args.pop("reasoning") or args.pop("reason")` leaves `reason` in args
    whenever `reasoning` is truthy, and the TypeError comes straight back."""
    out, body, logged = _run_agent_with_first_call(
        tmp_runs_dir,
        _tc("call_reason", "list_docs",
            json.dumps({"reasoning": "the real one", "reason": "the stray one"})),
    )

    assert out["success"] is True
    assert "error" not in body, f"a call sending both must still dispatch, got {body}"
    reasoning_logs = [b for s, b in logged if s.startswith("Reasoning (list_docs)")]
    assert reasoning_logs == ["the real one"]
