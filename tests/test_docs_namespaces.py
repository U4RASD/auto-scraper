"""Tests for doc namespaces: two agents, one run dir, separate doc trees.

StrongAgent and the Explorer share a run dir in the --explore flow. A doc's
category is `<ns>_<tool_name>`, so the namespace is a folder level: each agent's
docs live in their own directory, and list_docs shows an agent only its own.

Categories are written out as literals here rather than built with category_for
— a test that asks the code how a category is spelled cannot catch the code
spelling it wrong.
"""
from pathlib import Path

import pytest

from config import AGENT_DOCS_NS, EXPLORER_DOCS_NS
from core import docs

AGENT = "agent_docs"
EXPLORER = "explorer_docs"


# --- category_for ----------------------------------------------------------

def test_category_for_format():
    assert docs.category_for("fetch_url", AGENT) == "agent_docs_fetch_url"
    assert docs.category_for("fetch_url", EXPLORER) == "explorer_docs_fetch_url"


def test_config_namespaces_are_what_the_code_writes():
    # the constants the agents actually pass, pinned against the literals above
    assert AGENT_DOCS_NS == AGENT
    assert EXPLORER_DOCS_NS == EXPLORER


def test_namespaces_are_not_prefixes_of_each_other():
    # list_docs filters with startswith(ns + "_"). If one namespace were a
    # prefix of another, that filter would leak one into the other and the whole
    # separation would be silently wrong.
    a, e = f"{AGENT_DOCS_NS}_", f"{EXPLORER_DOCS_NS}_"
    assert not a.startswith(e) and not e.startswith(a)


# --- where docs land on disk ----------------------------------------------

def test_agent_doc_lands_in_its_own_directory(tmp_path):
    env = docs.handle_doc("body", {}, "fetch_url", tmp_path, ns=AGENT, force=True)
    assert env["category"] == "agent_docs_fetch_url"
    assert (tmp_path / "docs" / "agent_docs_fetch_url" / f"{env['doc_id']}.txt").is_file()


def test_the_two_agents_write_to_separate_directories(tmp_path):
    a = docs.handle_doc("from the agent", {}, "fetch_url", tmp_path, ns=AGENT, force=True)
    e = docs.handle_doc("from the explorer", {}, "fetch_url", tmp_path, ns=EXPLORER, force=True)
    assert a["category"] != e["category"]
    root = tmp_path / "docs"
    assert sorted(p.name for p in root.iterdir()) == [
        "agent_docs_fetch_url", "explorer_docs_fetch_url",
    ]


# --- list_docs shows an agent only its own docs ---------------------------

def test_list_docs_hides_the_other_agents_docs(tmp_path):
    mine = docs.handle_doc("mine", {}, "fetch_url", tmp_path, ns=AGENT, force=True)
    theirs = docs.handle_doc("theirs", {}, "fetch_url", tmp_path, ns=EXPLORER, force=True)

    agent_view = docs.list_docs(tmp_path, ns=AGENT)
    explorer_view = docs.list_docs(tmp_path, ns=EXPLORER)

    assert [d["doc_id"] for d in agent_view] == [mine["doc_id"]]
    assert [d["doc_id"] for d in explorer_view] == [theirs["doc_id"]]


def test_list_docs_is_empty_when_only_the_other_agent_has_written(tmp_path):
    docs.handle_doc("theirs", {}, "fetch_url", tmp_path, ns=EXPLORER, force=True)
    assert docs.list_docs(tmp_path, ns=AGENT) == []


def test_list_docs_covers_every_tool_in_its_own_namespace(tmp_path):
    docs.handle_doc("a", {}, "fetch_url", tmp_path, ns=AGENT, force=True)
    docs.handle_doc("b", {}, "run_code", tmp_path, ns=AGENT, force=True)
    docs.handle_doc("c", {}, "fetch_sitemap", tmp_path, ns=EXPLORER, force=True)
    cats = {d["category"] for d in docs.list_docs(tmp_path, ns=AGENT)}
    assert cats == {"agent_docs_fetch_url", "agent_docs_run_code"}


# --- the read layer needs no namespace ------------------------------------
# view_doc / grep_doc / read_doc_lines resolve by the category handed back to
# them, so a longer category segment is all they ever see.

def test_view_and_grep_resolve_a_namespaced_category(tmp_path):
    env = docs.handle_doc("hello <TARGET> world", {}, "fetch_url",
                          tmp_path, ns=AGENT, force=True)
    cat, did = env["category"], env["doc_id"]
    assert docs.view_doc(tmp_path, cat, did)["text"] == "hello <TARGET> world"
    assert docs.grep_doc(tmp_path, cat, did, r"<TARGET>")["total_matches"] == 1


def test_read_doc_lines_resolves_a_namespaced_category(tmp_path):
    urls = ["https://x.com/a", "https://x.com/b"]
    env = docs.handle_doc("\n".join(urls), {}, "discover_result",
                          tmp_path, ns=EXPLORER, force=True)
    assert docs.read_doc_lines(tmp_path, env["category"], env["doc_id"]) == urls


def test_doc_path_accepts_a_namespaced_category(tmp_path):
    p = docs.doc_path(tmp_path, "agent_docs_fetch_url", "deadbeef00")
    assert p == tmp_path / "docs" / "agent_docs_fetch_url" / "deadbeef00.txt"


def test_doc_path_still_rejects_a_category_that_is_not_a_plain_segment(tmp_path):
    # lengthening the category must not have loosened the security boundary
    with pytest.raises(ValueError):
        docs.doc_path(tmp_path, "agent_docs/../escape", "deadbeef00")


# --- ns cannot be forgotten -----------------------------------------------

def test_handle_doc_requires_ns(tmp_path):
    # keyword-only, no default: a caller who forgets it fails loudly here rather
    # than silently filing into the other agent's namespace
    with pytest.raises(TypeError):
        docs.handle_doc("body", {}, "fetch_url", tmp_path)


def test_list_docs_requires_ns(tmp_path):
    with pytest.raises(TypeError):
        docs.list_docs(tmp_path)
