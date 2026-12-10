"""Tests for StrongAgent's doc store wiring.

Before this, StrongAgent's fetch_url returned up to 100KB of HTML straight into
the tool result. The agent loop appends every tool result to `messages`, so each
subsequent LLM call resent all of it — three fetches of a large page put a run
over the model's context limit before it had written any code.

fetch_url now funnels the HTML through the doc store, and the agent has the same
three read tools the Explorer has. Its docs live in their own namespace, so an
Explorer sharing the run dir neither sees them nor is seen.
"""
import json
from pathlib import Path

import pytest

from config import DOC_PREVIEW_CHARS, DOC_SIZE_THRESHOLD_CHARS
from core import docs
from core.agent import StrongAgent

EXPLORER_NS = "explorer_docs"


@pytest.fixture
def tmp_runs_dir(tmp_path, monkeypatch):
    """Keep StrongAgent's run dir inside tmp_path (mirrors the fixture in
    test_adversarial_review_fixes.py — it is defined there, not in conftest)."""
    d = tmp_path / "runs"
    d.mkdir()
    monkeypatch.setattr("config.RUNS_DIR", d)
    monkeypatch.setattr("core.agent.RUNS_DIR", d)
    return d


@pytest.fixture
def agent(tmp_runs_dir):
    return StrongAgent(url="http://example.com/article", goal="extract the article")


def _page(n: int = DOC_SIZE_THRESHOLD_CHARS + 5_000) -> str:
    """An HTML page with no newlines — the shape that made line addressing
    useless and the doc store necessary."""
    head = "<html><head>" + '<meta name="x" content="y">' * 40 + "</head><body>"
    body = "<p>filler</p>" * n
    return head + body + '<h1 class="headline">The Real Headline</h1></body></html>'


def _summary(html: str) -> dict:
    return {
        "status_code": 200,
        "final_url": "http://example.com/article",
        "content_type": "text/html",
        "title": "An Article",
        "meta_summary": {"description": "d"},
        "html": html,
    }


# --- the funnel ------------------------------------------------------------

def test_large_page_is_persisted_not_returned_inline(agent, monkeypatch):
    html = _page()
    monkeypatch.setattr("core.agent.fetch_url_summary", lambda url: _summary(html))
    result = agent._tool_fetch_url("http://example.com/article")

    assert result["doc_id"] is not None
    assert "html" not in result                       # the bulk is gone from the result
    assert len(result["preview"]) == DOC_PREVIEW_CHARS
    # what actually goes into `messages` is the serialized result — that is the
    # thing that used to be ~100KB and got resent on every subsequent call
    assert len(json.dumps(result)) < len(html) // 10


def test_meta_stays_inline_beside_the_doc_handle(agent, monkeypatch):
    monkeypatch.setattr("core.agent.fetch_url_summary", lambda url: _summary(_page()))
    result = agent._tool_fetch_url("http://example.com/article")
    assert result["status_code"] == 200
    assert result["title"] == "An Article"
    assert result["content_type"] == "text/html"
    assert result["category"] and result["chunk_count"] > 1


def test_small_page_still_comes_back_whole(agent, monkeypatch):
    html = "<html><body><h1>Short</h1></body></html>"
    monkeypatch.setattr("core.agent.fetch_url_summary", lambda url: _summary(html))
    result = agent._tool_fetch_url("http://example.com/article")
    assert result["doc_id"] is None
    assert result["preview"] == html


def test_fetch_error_passes_straight_through(agent, monkeypatch):
    monkeypatch.setattr("core.agent.fetch_url_summary",
                        lambda url: {"error": "ConnectError: nope"})
    result = agent._tool_fetch_url("http://example.com/article")
    assert result == {"error": "ConnectError: nope"}


def test_the_stored_doc_is_the_page_verbatim(agent, monkeypatch):
    html = _page()
    monkeypatch.setattr("core.agent.fetch_url_summary", lambda url: _summary(html))
    env = agent._tool_fetch_url("http://example.com/article")
    on_disk = docs.resolve_doc(agent.run_dir, env["category"], env["doc_id"])
    assert on_disk.read_text(encoding="utf-8") == html


# --- the read tools --------------------------------------------------------

def test_grep_then_view_reaches_markup_below_the_preview(agent, monkeypatch):
    """The workflow the prompt asks for: the headline is far past the preview,
    so grep for it and view the chunk it reports."""
    html = _page()
    monkeypatch.setattr("core.agent.fetch_url_summary", lambda url: _summary(html))
    env = agent._tool_fetch_url("http://example.com/article")
    assert "The Real Headline" not in env["preview"]          # not in the head

    hits = agent._tool_grep_doc(env["doc_id"], env["category"], r'<h1 class="[^"]+">')
    assert hits["total_matches"] == 1
    window = agent._tool_view_doc(env["doc_id"], env["category"],
                                  offset=hits["matches"][0]["chunk"], limit=2)
    assert "The Real Headline" in window["text"]
    # and the window is raw page text, so a selector written against it holds
    assert '<h1 class="headline">' in window["text"]


def test_list_docs_finds_a_doc_whose_result_has_scrolled_away(agent, monkeypatch):
    monkeypatch.setattr("core.agent.fetch_url_summary", lambda url: _summary(_page()))
    env = agent._tool_fetch_url("http://example.com/article")
    listed = agent._tool_list_docs()["docs"]
    assert [d["doc_id"] for d in listed] == [env["doc_id"]]
    assert listed[0]["chunk_count"] == env["chunk_count"]


def test_view_doc_paging_terminates(agent, monkeypatch):
    monkeypatch.setattr("core.agent.fetch_url_summary", lambda url: _summary(_page()))
    env = agent._tool_fetch_url("http://example.com/article")
    seen, offset, calls = "", 0, 0
    while offset is not None:
        r = agent._tool_view_doc(env["doc_id"], env["category"], offset=offset)
        seen += r["text"]
        offset = r["next_offset"]
        calls += 1
        assert calls < 500
    assert len(seen) == env["byte_size"]  # ascii fixture: chars == bytes


# --- namespace separation, in the shared run dir --------------------------

def test_agent_docs_land_in_the_agent_namespace(agent, monkeypatch):
    monkeypatch.setattr("core.agent.fetch_url_summary", lambda url: _summary(_page()))
    env = agent._tool_fetch_url("http://example.com/article")
    assert env["category"] == "agent_docs_fetch_url"


def test_agent_does_not_list_explorer_docs_in_a_shared_run_dir(agent, monkeypatch):
    """The --explore flow hands the agent's run_dir to the Explorer, so both
    write docs into one tree. Each must see only its own."""
    monkeypatch.setattr("core.agent.fetch_url_summary", lambda url: _summary(_page()))
    mine = agent._tool_fetch_url("http://example.com/article")
    theirs = docs.handle_doc("explorer page", {}, "fetch_url", agent.run_dir,
                             ns=EXPLORER_NS, force=True)

    assert [d["doc_id"] for d in agent._tool_list_docs()["docs"]] == [mine["doc_id"]]
    assert [d["doc_id"] for d in docs.list_docs(agent.run_dir, ns=EXPLORER_NS)] \
        == [theirs["doc_id"]]


# --- dispatch --------------------------------------------------------------

def test_the_three_tools_are_reachable_through_dispatch(agent, monkeypatch):
    monkeypatch.setattr("core.agent.fetch_url_summary", lambda url: _summary(_page()))
    env = agent._dispatch("fetch_url", {"url": "http://example.com/article"})
    assert env["doc_id"]
    assert agent._dispatch("list_docs", {})["docs"]
    assert agent._dispatch(
        "grep_doc",
        {"doc_id": env["doc_id"], "category": env["category"], "pattern": "headline"},
    )["total_matches"] == 1
    assert agent._dispatch(
        "view_doc", {"doc_id": env["doc_id"], "category": env["category"]},
    )["offset"] == 0


def test_a_bad_doc_reference_is_a_recoverable_tool_result(agent):
    # the model can mistype a doc_id; that must come back as an error result it
    # can react to, not raise out of the loop
    out = agent._dispatch("view_doc", {"doc_id": "nope", "category": "agent_docs_fetch_url"})
    assert "error" in out
