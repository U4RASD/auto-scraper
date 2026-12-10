"""Tests for run_code's result doc and finish-by-reference.

Two problems, one fix.

run_code returned the strategy's whole return value into the tool result. An
extracted article body is as large as the page it came from, and the agent loop
resends every tool result on every later LLM call.

And finish asked the model to retype that extraction into `data`. It would not:
in the test runs, an attempt extracted a headline, author, date and 35 body
paragraphs, and finish arrived with `data: null`. A 32,000-character transcript
went the same way. Both runs reported success.

So the payload now goes to a doc and finish points at it. And a success with no
meaningful data is downgraded, because Router._validate applies exactly that
check to every saved strategy on reuse.
"""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from config import MAX_FINISH_RETRIES
from core import docs, validator
from core.agent import StrongAgent

EXTRACTED = {
    "headline": "A Headline",
    "author": "A Writer",
    "body_paragraphs": ["p" * 400 for _ in range(60)],
}


@pytest.fixture
def tmp_runs_dir(tmp_path, monkeypatch):
    d = tmp_path / "runs"
    d.mkdir()
    monkeypatch.setattr("config.RUNS_DIR", d)
    monkeypatch.setattr("core.agent.RUNS_DIR", d)
    return d


@pytest.fixture
def agent(tmp_runs_dir):
    return StrongAgent(url="http://example.com/article", goal="extract the article")


def _sandbox(strategy_return, status="ok", **extra):
    """A sandbox result in the shape _docker_run produces."""
    out = {
        "status": status,
        "result": strategy_return,
        "logs": "",
        "exit_code": 0,
        "logs_empty": True,
        "stderr_bytes": 0,
    }
    out.update(extra)
    return out


@pytest.fixture
def run_returns(monkeypatch):
    """Make run_code return a given strategy result without touching Docker."""
    def install(strategy_return, status="ok", **extra):
        monkeypatch.setattr(
            "core.agent.run_code",
            lambda **kw: _sandbox(strategy_return, status=status, **extra),
        )
    return install


# --- the payload leaves the tool result ------------------------------------

def test_payload_goes_to_a_doc_not_the_tool_result(agent, run_returns):
    run_returns({"status": "ok", "data": EXTRACTED})
    env = agent._tool_run_code("def run(u,g,h=None): ...")

    assert env["doc_id"] and env["category"] == "agent_docs_run_code"
    assert "result" not in env and "data" not in env
    # what actually lands in `messages` and gets resent every later call
    assert len(json.dumps(env)) < len(json.dumps(EXTRACTED)) // 10


def test_small_result_is_still_persisted(agent, run_returns):
    """force=True: finish must be able to reference any attempt, not only the
    big ones, so the envelope shape never depends on size."""
    run_returns({"status": "ok", "data": {"title": "short"}})
    assert agent._tool_run_code("code")["doc_id"] is not None


def test_the_doc_holds_the_extraction_verbatim(agent, run_returns):
    """`data` alone, not the status envelope around it. The doc is what finish
    hands back, so anything else on disk would mean the run reported one shape
    here and another through output.json — and the prompt tells the model that
    doc IS the output."""
    run_returns({"status": "ok", "data": EXTRACTED})
    env = agent._tool_run_code("code")
    stored = docs.read_doc_text(agent.run_dir, env["category"], env["doc_id"])
    assert json.loads(stored) == EXTRACTED
    assert "status" not in json.loads(stored)


def test_the_verdict_stays_inline(agent, run_returns):
    run_returns({"status": "ok", "data": EXTRACTED})
    env = agent._tool_run_code("code")
    assert env["attempt"] == 1
    assert env["status"] == "ok" and env["strategy_status"] == "ok"
    assert env["data_keys"] == ["author", "body_paragraphs", "headline"]
    assert env["data_present"] is True


def test_a_failed_attempt_reports_why_inline(agent, run_returns):
    run_returns({"status": "error", "reason": "selector matched nothing"})
    env = agent._tool_run_code("code")
    assert env["strategy_status"] == "error"
    assert env["reason"] == "selector matched nothing"
    assert env["data_present"] is False


def test_a_sandbox_failure_reports_why_inline(agent, run_returns):
    run_returns(None, status="contract_error", message="strategy missing run() function")
    env = agent._tool_run_code("code")
    assert env["status"] == "contract_error"
    assert env["message"] == "strategy missing run() function"
    assert env["data_present"] is False


def test_extractions_json_is_still_written(agent, run_returns):
    """Kept alongside the doc: the doc is the model's handle, this is the record
    on disk with the logs and exit code."""
    run_returns({"status": "ok", "data": EXTRACTED})
    agent._tool_run_code("code")
    saved = json.loads((agent.run_dir / "extractions" / "iter_1.json").read_text(encoding="utf-8"))
    assert saved["result"]["data"] == EXTRACTED


# --- finish resolves the reference ----------------------------------------

def test_finish_resolves_the_full_extraction(agent, run_returns):
    run_returns({"status": "ok", "data": EXTRACTED})
    env = agent._tool_run_code("code")
    data, err = agent._resolve_result_data(
        {"data_doc_id": env["doc_id"], "data_doc_category": env["category"]}
    )
    assert err is None
    assert data == EXTRACTED          # nothing retyped, nothing truncated


def test_finish_reads_only_data_not_the_fields_beside_it(agent, run_returns):
    """Same shape the router reads on reuse — not the whole return value. The
    unwrapping happens at the write now, so the doc never held `count` either."""
    run_returns({"status": "ok", "data": {"title": "T"}, "count": 1})
    env = agent._tool_run_code("code")
    data, _ = agent._resolve_result_data(
        {"data_doc_id": env["doc_id"], "data_doc_category": env["category"]}
    )
    assert data == {"title": "T"}
    assert "count" not in data


def test_missing_reference_is_an_error_not_a_crash(agent):
    data, err = agent._resolve_result_data({})
    assert data is None and "data_doc_id" in err


def test_unresolvable_reference_is_an_error(agent):
    data, err = agent._resolve_result_data(
        {"data_doc_id": "deadbeef", "data_doc_category": "agent_docs_run_code"}
    )
    assert data is None and "did not resolve" in err


def test_a_flat_strategy_return_resolves_to_nothing(agent, run_returns):
    """The toscrape_quote_list shape: correct extraction, no `data` key. The
    router rejects it as empty_data on reuse, so finish must not bless it.

    It resolves to {} rather than None: the doc always holds an object, so an
    attempt that extracted nothing is readable and empty rather than a type
    error. has_meaningful_data is what stops it — the same check the router
    applies."""
    run_returns({"status": "ok", "url": "u", "count": 10, "quotes": [{"text": "q"}]})
    env = agent._tool_run_code("code")
    data, err = agent._resolve_result_data(
        {"data_doc_id": env["doc_id"], "data_doc_category": env["category"]}
    )
    assert (data, err) == ({}, None)
    assert not validator.has_meaningful_data(data)


# --- end to end: run() drives run_code -> finish(data_doc_id) -------------

def _tc(call_id, name, args_obj):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args_obj)),
    )


def _agent_msg(tool_calls):
    msg = SimpleNamespace(
        content="",
        tool_calls=tool_calls,
        model_dump=lambda exclude_none=False: {
            "role": "assistant", "content": "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tool_calls
            ],
        },
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_end_to_end_finish_by_docref(agent, run_returns):
    """The headline: the extraction reaches the user through the doc, not by
    being retyped into finish."""
    run_returns({"status": "ok", "data": EXTRACTED})
    captured = {}

    def fake_chat(*a, **k):
        if "ran" not in captured:
            captured["ran"] = True
            return _agent_msg([_tc("c1", "run_code", {"code": "def run(u,g,h=None): ...",
                                                      "reasoning": "r", "subagent_considered": "n"})])
        env = captured["env"]
        return _agent_msg([_tc("c2", "finish", {
            "success": True, "summary": "done", "reasoning": "r",
            "data_doc_id": env["doc_id"], "data_doc_category": env["category"],
        })])

    orig = StrongAgent._tool_run_code

    def spy(self, code):
        env = orig(self, code)
        captured["env"] = env
        return env

    with patch.object(StrongAgent, "_tool_run_code", spy), \
         patch("core.agent.chat", side_effect=fake_chat):
        out = agent.run()

    assert out["success"] is True
    assert out["data"] == EXTRACTED         # resolved from the doc
    assert "data_error" not in out
    written = json.loads((agent.run_dir / "output.json").read_text(encoding="utf-8"))
    assert written["data"] == EXTRACTED


def test_success_without_a_reference_is_downgraded(agent, run_returns):
    """What the test runs actually produced: success=true and no data. The
    router rejects an empty result on reuse, so the agent must not report one
    as a win."""
    run_returns({"status": "ok", "data": EXTRACTED})

    def fake_chat(*a, **k):
        return _agent_msg([_tc("c1", "finish", {
            "success": True, "summary": "done", "reasoning": "r",
        })])

    with patch("core.agent.chat", side_effect=fake_chat):
        out = agent.run()

    assert out["success"] is False
    assert out["data"] is None
    assert "data_doc_id" in out["data_error"]


def test_success_on_an_empty_result_is_downgraded(agent, run_returns):
    """A reference that resolves, to an attempt that extracted nothing."""
    run_returns({"status": "ok", "data": {"title": "", "body": []}})
    captured = {}

    def fake_chat(*a, **k):
        if "ran" not in captured:
            captured["ran"] = True
            return _agent_msg([_tc("c1", "run_code", {"code": "x", "reasoning": "r",
                                                      "subagent_considered": "n"})])
        env = captured["env"]
        return _agent_msg([_tc("c2", "finish", {
            "success": True, "summary": "done", "reasoning": "r",
            "data_doc_id": env["doc_id"], "data_doc_category": env["category"],
        })])

    orig = StrongAgent._tool_run_code

    def spy(self, code):
        env = orig(self, code)
        captured["env"] = env
        return env

    with patch.object(StrongAgent, "_tool_run_code", spy), \
         patch("core.agent.chat", side_effect=fake_chat):
        out = agent.run()

    # The reference resolves, but to nothing — so it is downgraded. finish now
    # nudges the model first (a resolvable-but-empty result is treated the same
    # as a missing one), so this only lands after the retry budget is spent.
    assert out["success"] is False
    assert "data_error" in out


def test_an_honest_failure_is_left_alone(agent):
    """success=False needs no reference and must not be rewritten."""
    def fake_chat(*a, **k):
        return _agent_msg([_tc("c1", "finish", {
            "success": False, "summary": "site is JS-only", "reasoning": "r",
        })])

    with patch("core.agent.chat", side_effect=fake_chat):
        out = agent.run()

    assert out["success"] is False
    assert out["summary"] == "site is JS-only"
    assert "data_error" not in out


# --- compare_to_truth takes a reference too -------------------------------

def test_compare_to_truth_reads_the_extraction_from_the_doc(tmp_runs_dir, run_returns):
    """Without this it would be the same retyping problem one tool over: the
    payload is no longer in context, so the model cannot hand it over."""
    truth = {"headline": "A Headline", "author": "A Writer"}
    agent = StrongAgent(url="http://example.com/a", goal="g", truth=truth)
    run_returns({"status": "ok", "data": EXTRACTED})
    env = agent._tool_run_code("code")

    diff = agent._tool_compare_to_truth(env["doc_id"], env["category"])
    assert diff["match"] is True
    assert sorted(diff["matches"]) == ["author", "headline"]


def test_compare_to_truth_reports_a_mismatch(tmp_runs_dir, run_returns):
    agent = StrongAgent(url="http://example.com/a", goal="g",
                        truth={"headline": "Something Else"})
    run_returns({"status": "ok", "data": EXTRACTED})
    env = agent._tool_run_code("code")

    diff = agent._tool_compare_to_truth(env["doc_id"], env["category"])
    assert diff["match"] is False
    assert diff["wrong"][0]["field"] == "headline"


def test_compare_to_truth_bad_reference_is_recoverable(tmp_runs_dir):
    agent = StrongAgent(url="http://example.com/a", goal="g", truth={"a": 1})
    out = agent._tool_compare_to_truth("deadbeef", "agent_docs_run_code")
    assert "error" in out and "did not resolve" in out["error"]


def test_compare_to_truth_without_truth_is_recoverable(agent, run_returns):
    run_returns({"status": "ok", "data": EXTRACTED})
    env = agent._tool_run_code("code")
    out = agent._tool_compare_to_truth(env["doc_id"], env["category"])
    assert "error" in out and "no truth" in out["error"]


def test_compare_to_truth_is_reachable_through_dispatch(tmp_runs_dir, run_returns):
    agent = StrongAgent(url="http://example.com/a", goal="g",
                        truth={"headline": "A Headline"})
    run_returns({"status": "ok", "data": EXTRACTED})
    env = agent._tool_run_code("code")
    out = agent._dispatch("compare_to_truth", {
        "data_doc_id": env["doc_id"], "data_doc_category": env["category"],
    })
    assert out["match"] is True


# ---- finish nudges instead of silently downgrading a forgotten reference ----
#
# data_doc_id/data_doc_category are `required` in the schema now, but providers
# do not all enforce `required`, and in practice the model was calling finish
# with success=true and no reference on every run — the extraction was done, the
# pointer just never made it into the call. A silent downgrade turned a good run
# into a reported failure. finish now hands that back as a tool error so the
# model can retry, the same way it already recovers from malformed args, with a
# bounded budget so a model that never complies still terminates.


def _run_code_msg():
    return _agent_msg([_tc("rc", "run_code",
                           {"code": "x", "reasoning": "r", "subagent_considered": "n"})])


def test_forgotten_reference_is_nudged_then_recovers(agent, run_returns):
    run_returns({"status": "ok", "data": EXTRACTED})
    captured = {}
    calls = {"n": 0}

    def fake_chat(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return _run_code_msg()
        if calls["n"] == 2:
            # success claimed, reference forgotten (empty strings pass `required`)
            return _agent_msg([_tc("f1", "finish", {
                "success": True, "summary": "done", "reasoning": "r",
                "data_doc_id": "", "data_doc_category": "",
            })])
        # nudged: now supply the real reference
        env = captured["env"]
        return _agent_msg([_tc("f2", "finish", {
            "success": True, "summary": "done", "reasoning": "r",
            "data_doc_id": env["doc_id"], "data_doc_category": env["category"],
        })])

    orig = StrongAgent._tool_run_code

    def spy(self, code):
        env = orig(self, code)
        captured["env"] = env
        return env

    with patch.object(StrongAgent, "_tool_run_code", spy), \
         patch("core.agent.chat", side_effect=fake_chat):
        out = agent.run()

    assert out["success"] is True
    assert out["data"] == EXTRACTED
    assert "data_error" not in out
    assert agent.finish_retries == 1          # nudged once, then got it right


def test_a_model_that_never_references_terminates(agent, run_returns):
    """The budget is a ceiling: a model that keeps claiming success with no
    reference is downgraded and the run ends, rather than looping forever."""
    def fake_chat(*a, **k):
        return _agent_msg([_tc("f", "finish", {
            "success": True, "summary": "done", "reasoning": "r",
            "data_doc_id": "", "data_doc_category": "",
        })])

    with patch("core.agent.chat", side_effect=fake_chat):
        out = agent.run()

    assert out["success"] is False
    assert "data_error" in out
    assert agent.finish_retries == MAX_FINISH_RETRIES


def test_honest_failure_is_not_nudged(agent):
    """success=false needs no reference — it finishes on the first call, no
    retry, no data_error."""
    def fake_chat(*a, **k):
        return _agent_msg([_tc("f", "finish", {
            "success": False, "summary": "js-only site", "reasoning": "r",
            "data_doc_id": "", "data_doc_category": "",
        })])

    with patch("core.agent.chat", side_effect=fake_chat):
        out = agent.run()

    assert out["success"] is False
    assert out["summary"] == "js-only site"
    assert "data_error" not in out
    assert agent.finish_retries == 0


# --------------------------------------------------------------------------
# Design invariants carried by wording
#
# What resolves through finish is decided by _resolve_result_data and pinned by
# the tests above. The prompt and the tool descriptions are the only thing that
# tells the MODEL that, and nothing about them is executable — they drifted once
# already: all three said a subagent result was "not something you hand to
# finish()" while test_parent_can_finish_on_a_strong_subagent_result asserted
# the opposite, and every test still passed. These fail instead.
# --------------------------------------------------------------------------

def _prompt():
    from core.agent import _SYSTEM_PROMPT
    return _SYSTEM_PROMPT


def _tool(name):
    from core.agent import TOOLS_SCHEMA
    return next(t["function"] for t in TOOLS_SCHEMA if t["function"]["name"] == name)


def _subagent_section():
    return _prompt().split("Subagents (spawn_subagent)")[1]


def test_the_prompt_does_not_deny_that_a_strong_result_resolves():
    """The drift that prompted these tests. A strong subagent result IS
    finishable — it is written into the parent's own store precisely so the
    parent can hand back the child's work — so the prompt must not tell the
    model otherwise and cost it a whole re-run."""
    section = _subagent_section()
    assert "not something you hand to finish()" not in section
    assert "reproduce it with your own run_code" not in section


@pytest.mark.parametrize("phrase", [
    'kind="strong" result is an extraction',   # it resolves
    "finish on it directly",                   # and the model is told so
    'kind="explorer" result is a URL list',    # this one does not
    "never the run's output",                  # stated, not implied
])
def test_the_prompt_separates_the_two_subagent_kinds(phrase):
    """One kind resolves and one cannot. Collapsing them into a single rule is
    what produced the wrong rule last time, in either direction."""
    assert phrase in _subagent_section()


def test_the_spawn_tool_description_agrees_with_the_prompt():
    """A tool description is read at the moment of the call, the prompt is read
    once. When they disagree the model follows the nearer one, so the split has
    to be stated in both places."""
    desc = _tool("spawn_subagent")["description"]
    assert "not something to hand to finish()" not in desc
    assert "may be passed to finish() directly" in desc
    assert "cannot" in desc and "URL list" in desc


def test_finish_names_every_category_that_actually_resolves():
    """The schema used to hedge with "normally agent_docs_run_code", which is
    how the model learns a rule the code does not enforce. Name both."""
    desc = _tool("finish")["parameters"]["properties"]["data_doc_category"]["description"]
    assert "agent_docs_run_code" in desc
    assert "agent_docs_spawn_subagent_strong" in desc
    assert "normally" not in desc


def test_every_category_the_prompt_names_is_one_that_resolves(agent, run_returns):
    """The prose and _resolve_result_data cannot be checked against each other
    by reading them, so check them against each other by running them: every
    category the finish schema advertises must actually come back without an
    error, and the one it omits must not."""
    run_returns({"status": "ok", "data": EXTRACTED})
    advertised = _tool("finish")["parameters"]["properties"]["data_doc_category"]["description"]

    run_env = agent._tool_run_code("code")
    sub_env = docs.handle_doc(
        json.dumps({"headline": "child"}), {"kind": "strong"},
        "spawn_subagent_strong", agent.run_dir, ns=agent.docs_ns, force=True,
    )
    for env in (run_env, sub_env):
        assert env["category"] in advertised
        _, err = agent._resolve_result_data(
            {"data_doc_id": env["doc_id"], "data_doc_category": env["category"]}
        )
        assert err is None, f"{env['category']} is advertised but does not resolve"

    # and the one that is deliberately not advertised stays unresolvable
    page = docs.handle_doc("<html>x</html>", {"status_code": 200},
                           "fetch_url", agent.run_dir, ns=agent.docs_ns, force=True)
    assert page["category"] not in advertised
    _, err = agent._resolve_result_data(
        {"data_doc_id": page["doc_id"], "data_doc_category": page["category"]}
    )
    assert err is not None
