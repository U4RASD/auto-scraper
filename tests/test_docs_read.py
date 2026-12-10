"""Tests for the doc read layer: resolve / list_docs / view_doc / grep_doc.

The read layer addresses a doc by CHUNK — a chunk is DOC_CHUNK_CHARS characters,
so chunk k is characters [k*W, (k+1)*W). These tests are written against docs
with and without line structure on purpose: the bug this layer replaced only
showed up on a doc with no newlines, where a line offset could name nothing but
the whole document.
"""
from pathlib import Path

import pytest

from config import DOC_CHUNK_CHARS as W, DOC_GREP_MAX_MATCHES, DOC_VIEW_MAX_CHUNKS
from core import docs

NS = "explorer_docs"

VIEW_CAP = W * DOC_VIEW_MAX_CHUNKS


def _persist(run_dir: Path, text: str, tool: str = "fetch_url"):
    """Persist exactly this text as a doc (force, so size never matters).
    Returns (category, doc_id, envelope)."""
    env = docs.handle_doc(text, {}, tool, run_dir, ns=NS, force=True)
    return env["category"], env["doc_id"], env


def _lines(n: int, prefix: str = "line") -> str:
    return "\n".join(f"{prefix}{i}" for i in range(n))


# --- resolve ---------------------------------------------------------------

def test_resolve_finds_by_id_across_categories(tmp_path):
    cat, did, _ = _persist(tmp_path, "a\nb", tool="fetch_sitemap")
    p = docs.resolve_doc(tmp_path, cat, did)
    assert p.is_file() and p.stem == did


def test_resolve_rejects_bad_id(tmp_path):
    with pytest.raises(ValueError):
        docs.resolve_doc(tmp_path, "explorer_docs_fetch_url", "../../etc/passwd")


def test_resolve_unknown_id(tmp_path):
    (tmp_path / "docs").mkdir()
    with pytest.raises(ValueError):
        docs.resolve_doc(tmp_path, "explorer_docs_fetch_url", "deadbeef")


# --- chunk_count -----------------------------------------------------------

def test_chunk_count_math(tmp_path):
    assert docs.chunk_count("") == 0
    assert docs.chunk_count("x") == 1
    assert docs.chunk_count("x" * W) == 1
    assert docs.chunk_count("x" * (W + 1)) == 2
    assert docs.chunk_count("x" * (3 * W)) == 3


def test_envelope_reports_chunk_count_when_persisted(tmp_path):
    _, _, env = _persist(tmp_path, "x" * (2 * W + 5))
    assert env["chunk_count"] == 3


def test_envelope_reports_chunk_count_when_inline(tmp_path):
    # under threshold: nothing is persisted, but the model still learns the scale
    env = docs.handle_doc("hello", {}, "fetch_url", tmp_path, ns=NS)
    assert env["doc_id"] is None and env["chunk_count"] == 1


# --- list_docs -------------------------------------------------------------

def test_list_docs_empty(tmp_path):
    assert docs.list_docs(tmp_path, ns=NS) == []


def test_list_docs_reports_metadata(tmp_path):
    _, did, env = _persist(tmp_path, _lines(3, "l"))
    docs_list = docs.list_docs(tmp_path, ns=NS)
    assert len(docs_list) == 1
    d = docs_list[0]
    assert d["doc_id"] == did
    assert d["category"] == "explorer_docs_fetch_url"
    assert d["line_count"] == 3
    assert d["chunk_count"] == env["chunk_count"]


def test_list_docs_line_count_agrees_with_envelope(tmp_path):
    # regression for finding #8: handle_doc counted with splitlines() while
    # list_docs counted with count("\n") + 1, so a trailing newline made the two
    # disagree and the model planned against the wrong number.
    _, _, env = _persist(tmp_path, _lines(400, "u") + "\n")
    assert docs.list_docs(tmp_path, ns=NS)[0]["line_count"] == env["line_count"]


# --- view_doc: paging ------------------------------------------------------

def test_view_window_and_paging(tmp_path):
    text = "".join(str(i % 10) for i in range(10 * W))
    cat, did, _ = _persist(tmp_path, text)
    r = docs.view_doc(tmp_path, cat, did, offset=0, limit=2)
    assert r["text"] == text[:2 * W]
    assert r["has_more"] is True
    assert r["next_offset"] == 2
    r2 = docs.view_doc(tmp_path, cat, did, offset=r["next_offset"], limit=2)
    assert r2["text"] == text[2 * W:4 * W]


def test_view_default_limit_is_max_chunks(tmp_path):
    cat, did, _ = _persist(tmp_path, "y" * (10 * W))
    r = docs.view_doc(tmp_path, cat, did)
    assert len(r["text"]) == VIEW_CAP


def test_view_limit_is_capped(tmp_path):
    # the model cannot widen the window past the per-call maximum
    cat, did, _ = _persist(tmp_path, "y" * (100 * W))
    r = docs.view_doc(tmp_path, cat, did, limit=100)
    assert len(r["text"]) == VIEW_CAP


def test_view_limit_zero_still_makes_progress(tmp_path):
    # regression for finding #10: limit=0 returned nothing with has_more True,
    # so a paging agent looped forever.
    cat, did, _ = _persist(tmp_path, "y" * (10 * W))
    r = docs.view_doc(tmp_path, cat, did, offset=0, limit=0)
    assert len(r["text"]) == W
    assert r["next_offset"] == 1


def test_view_last_page_has_no_more(tmp_path):
    cat, did, _ = _persist(tmp_path, "z" * (W + 10))
    r = docs.view_doc(tmp_path, cat, did, offset=0, limit=4)
    assert r["has_more"] is False
    assert r["next_offset"] is None


def test_view_offset_past_end_is_empty_not_looping(tmp_path):
    cat, did, _ = _persist(tmp_path, "z" * (2 * W))
    r = docs.view_doc(tmp_path, cat, did, offset=999)
    assert r["text"] == "" and r["has_more"] is False and r["next_offset"] is None


# --- view_doc: the bug this layer exists for -------------------------------

def test_view_bounds_a_doc_with_no_line_structure(tmp_path):
    # finding #2: a minified page is ONE line, so the old line window returned
    # the whole document however small the cap was.
    html = "<html>" + "<a href='/x'>link</a>" * 20_000 + "</html>"
    assert "\n" not in html
    cat, did, env = _persist(tmp_path, html)
    r = docs.view_doc(tmp_path, cat, did)
    assert len(r["text"]) == VIEW_CAP
    assert env["line_count"] == 1 and env["chunk_count"] > 100


def test_view_reaches_the_tail_of_a_single_line_doc(tmp_path):
    html = "x" * (50 * W) + "<a href='/needle'>"
    cat, did, env = _persist(tmp_path, html)
    r = docs.view_doc(tmp_path, cat, did, offset=env["chunk_count"] - 1)
    assert "/needle" in r["text"]


def test_view_windows_stitch_back_to_the_source(tmp_path):
    # the fidelity guarantee: chunks are an address, not a format. Nothing is
    # inserted, truncated or marked, so a regex the model writes against what it
    # read still matches the real page.
    html = "<html>" + "<a href='/x'>link</a>" * 5_000 + "</html>"
    cat, did, _ = _persist(tmp_path, html)
    buf, offset, calls = "", 0, 0
    while offset is not None:
        r = docs.view_doc(tmp_path, cat, did, offset=offset)
        buf += r["text"]
        offset = r["next_offset"]
        calls += 1
    assert buf == html
    assert calls > 1


def test_crlf_content_survives_the_round_trip(tmp_path):
    # a page served with CRLF must come back exactly as fetched: Path.read_text
    # would translate \r\n to \n, and Path.write_text would translate \n to
    # os.linesep (so \r\n becomes \r\r\n on Windows) — either way the model
    # would be reading something the site never sent.
    html = "<html>\r\n<body>\r\n<a href='/en/p'>x</a>\r\n</body>\r\n</html>"
    cat, did, env = _persist(tmp_path, html)
    assert docs.resolve_doc(tmp_path, cat, did).read_bytes() == html.encode("utf-8")
    assert docs.view_doc(tmp_path, cat, did)["text"] == html
    assert env["chunk_count"] == docs.chunk_count(html)


def test_view_inserts_no_newlines(tmp_path):
    html = "<a href='/x'>" * 2_000
    cat, did, _ = _persist(tmp_path, html)
    assert "\n" not in docs.view_doc(tmp_path, cat, did)["text"]


# --- grep_doc --------------------------------------------------------------

def test_grep_returns_matched_text_and_chunk(tmp_path):
    text = "https://x.com/article/1\nhttps://x.com/tag/foo\nhttps://x.com/article/2"
    cat, did, _ = _persist(tmp_path, text)
    r = docs.grep_doc(tmp_path, cat, did, r"/article/\d")
    assert r["total_matches"] == 2
    assert [m["text"] for m in r["matches"]] == ["/article/1", "/article/2"]
    assert all(m["chunk"] == 0 for m in r["matches"])


def test_grep_returns_only_the_match_not_the_line(tmp_path):
    # on a minified doc the "line" is the whole page — returning it was the
    # other half of finding #2.
    html = "<html>" + "<a href='/en/p'>x</a>" * 10_000 + "</html>"
    cat, did, _ = _persist(tmp_path, html)
    r = docs.grep_doc(tmp_path, cat, did, r"href='/en/p'")
    assert r["returned"] == DOC_GREP_MAX_MATCHES
    assert all(m["text"] == "href='/en/p'" for m in r["matches"])
    assert len(str(r)) < len(html) // 10


def test_grep_total_matches_is_the_true_count(tmp_path):
    text = "\n".join(f"/article/{i}" for i in range(500))
    cat, did, _ = _persist(tmp_path, text)
    r = docs.grep_doc(tmp_path, cat, did, r"/article/")
    assert r["returned"] == DOC_GREP_MAX_MATCHES
    assert r["total_matches"] == 500          # not "100 or more"
    assert r["has_more"] is True


def test_grep_skip_pages_without_repeats_or_gaps(tmp_path):
    text = "\n".join(f"/article/{i}" for i in range(250))
    cat, did, _ = _persist(tmp_path, text)
    seen, skip = [], 0
    while True:
        r = docs.grep_doc(tmp_path, cat, did, r"/article/\d+", skip=skip)
        seen.extend(m["text"] for m in r["matches"])
        if not r["has_more"]:
            break
        skip += r["returned"]
    assert seen == [f"/article/{i}" for i in range(250)]


def test_grep_chunk_points_at_a_viewable_window(tmp_path):
    text = "q" * (7 * W) + "<a href='/en/needle'>" + "q" * W
    cat, did, _ = _persist(tmp_path, text)
    r = docs.grep_doc(tmp_path, cat, did, r"href='/en/needle'")
    # chunk is an int, so it goes straight back in as an offset
    v = docs.view_doc(tmp_path, cat, did, offset=r["matches"][0]["chunk"], limit=2)
    assert r["matches"][0]["text"] in v["text"]


def test_grep_straddling_match_reports_where_it_ends(tmp_path):
    text = "a" * (W - 5) + "<TARGETVALUE>" + "b" * W
    cat, did, _ = _persist(tmp_path, text)
    m = docs.grep_doc(tmp_path, cat, did, r"<TARGET[A-Z]+>")["matches"][0]
    assert m["chunk"] == 0 and m["spans_to"] == 1
    assert m["text"] == "<TARGETVALUE>"
    # the whole point: chunk is directly usable as a view_doc offset
    v = docs.view_doc(tmp_path, cat, did, offset=m["chunk"], limit=2)
    assert m["text"] in v["text"]


def test_grep_match_within_one_chunk_has_no_spans_to(tmp_path):
    cat, did, _ = _persist(tmp_path, "hello <TARGET> world")
    assert "spans_to" not in docs.grep_doc(tmp_path, cat, did, r"<TARGET>")["matches"][0]



def test_grep_finds_a_match_spanning_a_chunk_boundary(tmp_path):
    # grep must scan the whole text, never chunk by chunk — otherwise a match
    # sitting on a boundary would simply vanish.
    text = "a" * (W - 4) + "needle" + "b" * W
    cat, did, _ = _persist(tmp_path, text)
    assert docs.grep_doc(tmp_path, cat, did, r"needle")["total_matches"] == 1


def test_grep_no_matches(tmp_path):
    cat, did, _ = _persist(tmp_path, "nothing\nhere")
    r = docs.grep_doc(tmp_path, cat, did, r"zzz")
    assert r["total_matches"] == 0 and r["matches"] == [] and r["has_more"] is False


def test_grep_empty_pattern_rejected(tmp_path):
    cat, did, _ = _persist(tmp_path, "a")
    assert "error" in docs.grep_doc(tmp_path, cat, did, "")


def test_grep_pattern_is_regex_not_command(tmp_path):
    # A pattern with shell/command-looking metacharacters is only ever a regex
    # over the text — never executed, never a subprocess.
    cat, did, _ = _persist(tmp_path, "safe line\nanother")
    r = docs.grep_doc(tmp_path, cat, did, r"; rm -rf /")
    assert r.get("total_matches") == 0 and "error" not in r


def test_grep_invalid_regex_returns_error(tmp_path):
    cat, did, _ = _persist(tmp_path, "a")
    assert "error" in docs.grep_doc(tmp_path, cat, did, r"[unclosed")
