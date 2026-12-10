"""The run_code doc holds the extraction and nothing else.

Every test here pins one half of the invariant introduced when the doc stopped
carrying the strategy's status envelope:

    the doc is ALWAYS a JSON object — `data` unwrapped, `{}` when the attempt
    produced none — and the verdict (sandbox status, strategy status/reason,
    data_present) lives ONLY in the inline envelope.

Before this, a sandbox failure stored the four characters `null`, and
_resolve_result_data reported it as "not an object: NoneType" — a message about
a JSON type rather than about the timeout that actually happened.

No Docker, no network: run_code is stubbed per case.
"""
import json

import pytest

from core import docs as docs_store, validator
from core.agent import StrongAgent
from config import AGENT_DOCS_NS


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _agent(tmp_path, monkeypatch, sandbox_result):
    """A StrongAgent whose sandbox returns `sandbox_result`, nothing else stubbed."""
    a = StrongAgent.__new__(StrongAgent)
    a.attempt_n = 0
    a.run_dir = tmp_path
    a.docs_ns = AGENT_DOCS_NS
    a.url = "http://example.test"
    a.goal = "extract the thing"
    a.hints = None
    a.truth = None
    monkeypatch.setattr("core.agent.run_code", lambda **kw: sandbox_result)
    return a


def _doc_text(agent, env):
    return docs_store.read_doc_text(agent.run_dir, env["category"], env["doc_id"])


def _resolve(agent, env):
    return agent._resolve_result_data(
        {"data_doc_id": env.get("doc_id"), "data_doc_category": env.get("category")}
    )


OK_RUN = {"status": "ok", "exit_code": 0, "logs": "", "logs_empty": True, "stderr_bytes": 0}

SANDBOX_FAILURES = [
    pytest.param({"status": "timeout", "timeout_seconds": 120, "logs": ""}, id="timeout"),
    pytest.param({"status": "container_error", "exit_code": 125, "stdout": "",
                  "logs": "docker: daemon not running"}, id="container_error"),
    pytest.param({**OK_RUN, "status": "contract_error",
                  "message": "run() is not defined"}, id="contract_error"),
]


# --------------------------------------------------------------------------
# the doc holds `data`, unwrapped
#
# test_finish_by_docref.py owns "the doc holds the extraction verbatim" and the
# unresolvable-reference cases; this file covers what that one does not reach.
# --------------------------------------------------------------------------

def test_doc_shape_equals_what_finish_hands_back(tmp_path, monkeypatch):
    """The prompt tells the model "that doc IS the output" — it must be true."""
    extraction = {"headline": "h", "paragraphs": ["a", "b"]}
    a = _agent(tmp_path, monkeypatch,
               {**OK_RUN, "result": {"status": "ok", "data": extraction}})

    env = a._tool_run_code(code="...")
    data, err = _resolve(a, env)

    assert err is None
    assert data == json.loads(_doc_text(a, env)) == extraction


def test_large_unicode_extraction_round_trips_exactly(tmp_path, monkeypatch):
    extraction = {"transcript": "ابن رشد " * 4000, "count": 3, "paywalled": False}
    a = _agent(tmp_path, monkeypatch,
               {**OK_RUN, "result": {"status": "ok", "data": extraction}})

    env = a._tool_run_code(code="...")
    data, err = _resolve(a, env)

    assert err is None and data == extraction
    assert env["chunk_count"] > 1, "fixture should be big enough to span chunks"


# --------------------------------------------------------------------------
# a failed attempt resolves cleanly — review finding #1
# --------------------------------------------------------------------------

@pytest.mark.parametrize("sandbox_result", SANDBOX_FAILURES)
def test_a_sandbox_failure_stores_an_empty_object_not_null(tmp_path, monkeypatch, sandbox_result):
    a = _agent(tmp_path, monkeypatch, sandbox_result)

    env = a._tool_run_code(code="...")

    assert _doc_text(a, env) == "{}", "a failed attempt must never store `null`"


@pytest.mark.parametrize("sandbox_result", SANDBOX_FAILURES)
def test_a_sandbox_failures_doc_is_resolvable(tmp_path, monkeypatch, sandbox_result):
    """The gap review finding #10 named: the envelope was tested, the doc was not."""
    a = _agent(tmp_path, monkeypatch, sandbox_result)

    env = a._tool_run_code(code="...")
    data, err = _resolve(a, env)

    assert err is None, "resolving a failed attempt must not produce a type error"
    assert data == {}
    assert not validator.has_meaningful_data(data), "finish must downgrade this"


@pytest.mark.parametrize("sandbox_result", SANDBOX_FAILURES)
def test_the_verdict_stays_inline_when_the_doc_is_empty(tmp_path, monkeypatch, sandbox_result):
    a = _agent(tmp_path, monkeypatch, sandbox_result)

    env = a._tool_run_code(code="...")

    assert env["status"] == sandbox_result["status"]
    assert env["data_present"] is False
    assert env["doc_id"], "force=True: a doc exists even with nothing to store"


def test_strategy_level_error_stores_empty_and_keeps_reason_inline(tmp_path, monkeypatch):
    a = _agent(tmp_path, monkeypatch,
               {**OK_RUN, "result": {"status": "error", "reason": "selector matched nothing"}})

    env = a._tool_run_code(code="...")
    data, err = _resolve(a, env)

    assert _doc_text(a, env) == "{}"
    assert (data, err) == ({}, None)
    assert env["strategy_status"] == "error"
    assert env["reason"] == "selector matched nothing"


def test_structurally_present_but_empty_extraction_is_stored_verbatim(tmp_path, monkeypatch):
    """{} and {"title": ""} are different facts; only the second was extracted."""
    a = _agent(tmp_path, monkeypatch,
               {**OK_RUN, "result": {"status": "ok", "data": {"title": "", "items": []}}})

    env = a._tool_run_code(code="...")
    data, err = _resolve(a, env)

    assert json.loads(_doc_text(a, env)) == {"title": "", "items": []}
    assert err is None and env["data_present"] is False


# --------------------------------------------------------------------------
# `data` must be an object
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad_data, type_name", [
    (["a", "b"], "list"),
    ("just a string", "str"),
    (42, "int"),
])
def test_non_object_data_is_rejected_not_coerced_silently(tmp_path, monkeypatch, bad_data, type_name):
    a = _agent(tmp_path, monkeypatch,
               {**OK_RUN, "result": {"status": "ok", "data": bad_data}})

    env = a._tool_run_code(code="...")

    assert _doc_text(a, env) == "{}", "non-object data must not be stored"
    assert env["data_contract_error"] and type_name in env["data_contract_error"]


@pytest.mark.parametrize("bad_data", [["a", "b"], "just a string", 42])
def test_the_envelope_never_disagrees_with_the_doc(tmp_path, monkeypatch, bad_data):
    """data_present: true beside a doc holding {} is the bug this change removes."""
    a = _agent(tmp_path, monkeypatch,
               {**OK_RUN, "result": {"status": "ok", "data": bad_data}})

    env = a._tool_run_code(code="...")
    data, _ = _resolve(a, env)

    assert env["data_present"] is validator.has_meaningful_data(data)
    assert env["data_present"] is False


def test_a_flat_return_is_not_reported_as_a_contract_violation(tmp_path, monkeypatch):
    """No `data` key at all is an absent extraction, not a malformed one."""
    a = _agent(tmp_path, monkeypatch,
               {**OK_RUN, "result": {"status": "ok", "quotes": ["a", "b"], "count": 2}})

    env = a._tool_run_code(code="...")

    assert _doc_text(a, env) == "{}"
    assert env["data_contract_error"] is None
    assert env["data_present"] is False


# --------------------------------------------------------------------------
# resolving the wrong doc
# --------------------------------------------------------------------------

def test_pointing_at_a_fetched_page_names_the_category_to_use(tmp_path, monkeypatch):
    """Every doc_id is 16 hex chars; the model can and does mix them up."""
    a = _agent(tmp_path, monkeypatch, OK_RUN)
    page = docs_store.handle_doc("<html>" + "y" * 9000 + "</html>", {"status_code": 200},
                                 "fetch_url", tmp_path, ns=AGENT_DOCS_NS)

    data, err = _resolve(a, page)

    assert data is None
    assert "not a run_code result" in err
    # Names the one category that resolves, and points a subagent result at the
    # read tools rather than at finish.
    assert docs_store.category_for("run_code", AGENT_DOCS_NS) in err
    assert "view_doc/grep_doc" in err


# --------------------------------------------------------------------------
# compare_to_truth reads the same doc through the same helper
# --------------------------------------------------------------------------

def test_compare_to_truth_on_an_empty_attempt_reports_missing_fields(tmp_path, monkeypatch):
    a = _agent(tmp_path, monkeypatch, {"status": "timeout", "timeout_seconds": 120, "logs": ""})
    a.truth = {"title": "Expected"}

    env = a._tool_run_code(code="...")
    out = a._tool_compare_to_truth(data_doc_id=env["doc_id"], data_doc_category=env["category"])

    assert out["match"] is False
    assert out["missing"] == ["title"]
    assert "error" not in out, "an empty attempt diffs, it does not error"

