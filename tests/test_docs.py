"""Tests for the doc-store funnel (core/docs.py).

These drive the layer through ONE namespace; the separation between namespaces
is covered in test_docs_namespaces.py. Expected category strings are written out
as literals rather than built with category_for — a test that asks the code how a
category is spelled cannot catch the code spelling it wrong.
"""
from pathlib import Path

import pytest

from config import DOC_PREVIEW_CHARS, DOC_SIZE_THRESHOLD_CHARS
from core import docs

NS = "explorer_docs"


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return tmp_path


def _big() -> str:
    return "L" * (DOC_SIZE_THRESHOLD_CHARS + 500)


# --- under threshold: inline, nothing persisted ---------------------------

def test_small_bulk_inlined_not_persisted(run_dir):
    env = docs.handle_doc("hello", {"status_code": 200}, "fetch_url", run_dir, ns=NS)
    assert env["doc_id"] is None
    assert env["preview"] == "hello"
    assert not (run_dir / "docs").exists()


def test_threshold_boundary_is_inlined(run_dir):
    exact = "x" * DOC_SIZE_THRESHOLD_CHARS
    env = docs.handle_doc(exact, {}, "fetch_url", run_dir, ns=NS)
    assert env["doc_id"] is None
    assert env["preview"] == exact


# --- over threshold: persisted, preview truncated -------------------------

def test_large_bulk_persisted_with_truncated_preview(run_dir):
    big = _big()
    env = docs.handle_doc(big, {"status_code": 200}, "fetch_url", run_dir, ns=NS)
    assert env["doc_id"] is not None
    assert len(env["preview"]) == DOC_PREVIEW_CHARS
    path = docs.doc_path(run_dir, "explorer_docs_fetch_url", env["doc_id"])
    assert path.exists()
    assert path.read_text(encoding="utf-8") == big  # stored verbatim, full length


# --- envelope shape is uniform across both branches -----------------------

@pytest.mark.parametrize("bulk", ["small", _big()])
def test_envelope_shape_uniform(run_dir, bulk):
    env = docs.handle_doc(bulk, {"title": "T"}, "fetch_url", run_dir, ns=NS)
    for key in ("doc_id", "preview", "line_count", "byte_size", "category"):
        assert key in env
    assert env["title"] == "T"                 # meta passed through
    assert env["category"] == "explorer_docs_fetch_url"  # category = <ns>_<tool_name>


def test_meta_never_written_to_disk(run_dir):
    env = docs.handle_doc(_big(), {"secret_meta": "inline-only"}, "fetch_url", run_dir, ns=NS)
    disk = docs.doc_path(run_dir, "explorer_docs_fetch_url", env["doc_id"]).read_text(encoding="utf-8")
    assert "secret_meta" not in disk


def test_byte_and_line_counts(run_dir):
    env = docs.handle_doc("a\nb\nc", {}, "fetch_url", run_dir, ns=NS)
    assert env["line_count"] == 3
    assert env["byte_size"] == 5


# --- no dedup: same content twice -> two docs -----------------------------

def test_no_dedup_unique_ids(run_dir):
    big = _big()
    a = docs.handle_doc(big, {}, "fetch_url", run_dir, ns=NS)["doc_id"]
    b = docs.handle_doc(big, {}, "fetch_url", run_dir, ns=NS)["doc_id"]
    assert a and b and a != b


# --- security boundary: doc_path rejects traversal ------------------------

@pytest.mark.parametrize("bad", ["../../etc/passwd", "a/b", "..", "with space", ""])
def test_doc_path_rejects_non_id(run_dir, bad):
    with pytest.raises(ValueError):
        docs.doc_path(run_dir, "explorer_docs_fetch_url", bad)


def test_doc_path_rejects_bad_category(run_dir):
    with pytest.raises(ValueError):
        docs.doc_path(run_dir, "../escape", "deadbeef")


def test_doc_path_resolves_under_run_dir(run_dir):
    p = docs.doc_path(run_dir, "explorer_docs_fetch_url", "deadbeef00")
    assert p == run_dir / "docs" / "explorer_docs_fetch_url" / "deadbeef00.txt"
