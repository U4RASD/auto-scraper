"""grep_doc anchoring: ``^`` and ``$`` must bind per line, not per doc.

The docs the model greps most are one item per line — a sitemap doc's
``url\\t<page>`` rows, a discover_result doc's URLs. Without ``re.MULTILINE``
an anchored pattern matched at most once on those, so the idiom fetch_sitemap's
own tool description tells the model to use returned 1 on a doc with 115,052
matching lines, and no anchored check of a discover result was possible before
finish. These pin the fix and the two things it must not become.
"""
import re

from config import DOC_CHUNK_CHARS, EXPLORER_DOCS_NS
from core import docs

NS = EXPLORER_DOCS_NS


def _doc(tmp_path, text, tool="discover_result"):
    env = docs.handle_doc(text, {}, tool, tmp_path, ns=NS, force=True)
    return env["category"], env["doc_id"]


def test_caret_anchors_every_line_not_just_the_first(tmp_path):
    """The sitemap idiom. One line per page, all of them reachable."""
    lines = [f"url\thttps://x.com/{i}" for i in range(50)]
    lines.insert(20, "sitemap\thttps://x.com/deeper.xml")   # a row of the other kind
    cat, doc_id = _doc(tmp_path, "\n".join(lines), tool="fetch_sitemap")

    pages = docs.grep_doc(tmp_path, cat, doc_id, r"^url\t")
    subs = docs.grep_doc(tmp_path, cat, doc_id, r"^sitemap\t")

    assert pages["total_matches"] == 50
    assert subs["total_matches"] == 1


def test_dollar_anchors_every_line(tmp_path):
    cat, doc_id = _doc(tmp_path, "\n".join(["a.xml", "b.html", "c.xml"]))
    assert docs.grep_doc(tmp_path, cat, doc_id, r"\.xml$")["total_matches"] == 2


def test_dollar_needs_carriage_return_opt_in_on_a_crlf_doc(tmp_path):
    """Python's ``$`` matches before ``\\n``, never before ``\\r\\n``. Fetched
    pages are stored exactly as served, so this is why the tool description
    tells the model to write ``\\r?$``."""
    cat, doc_id = _doc(tmp_path, "a.xml\r\nb.xml\r\n", tool="fetch_url")

    assert docs.grep_doc(tmp_path, cat, doc_id, r"\.xml$")["total_matches"] == 0
    assert docs.grep_doc(tmp_path, cat, doc_id, r"\.xml\r?$")["total_matches"] == 2


def test_anchors_reach_past_the_first_chunk(tmp_path):
    """The scan is over the whole doc, not chunk 0 — matches beyond the first
    chunk boundary are found and carry their real chunk number.

    Each line is deliberately half a chunk wide, so the third match is past the
    first boundary no matter what DOC_GREP_MAX_MATCHES is set to.
    """
    pad = "a" * (DOC_CHUNK_CHARS // 2)
    n = 8
    cat, doc_id = _doc(tmp_path, "\n".join(f"https://x.com/{pad}{i}" for i in range(n)))

    res = docs.grep_doc(tmp_path, cat, doc_id, r"^https://x\.com/")
    assert res["total_matches"] == n
    assert max(m["chunk"] for m in res["matches"]) > 0


def test_dot_still_stops_at_a_newline(tmp_path):
    """MULTILINE only — NOT DOTALL. A greedy ``.*`` must not swallow the doc;
    that is the runaway match the chunked read layer exists to prevent."""
    cat, doc_id = _doc(tmp_path, "\n".join(["start one", "start two", "start three"]))

    assert docs.grep_doc(tmp_path, cat, doc_id, r"start.*")["total_matches"] == 3
    assert docs.grep_doc(tmp_path, cat, doc_id, r"one.*three")["total_matches"] == 0


def test_the_anchoring_docs_say_what_they_mean():
    """The docstring and the tool descriptions are not raw strings, so a single
    backslash in ``\\r?$`` is interpreted rather than written. That mangled the
    one paragraph whose whole job is to tell a reader to write ``\\r?$`` on a
    CRLF doc: it ended up holding an actual carriage return instead.

    The tool descriptions matter more than the docstring — that text is what
    the model is handed, so a mangled escape there teaches it a pattern that
    cannot match.
    """
    from core.agent import TOOLS_SCHEMA
    from core.explorer import _BASE_TOOLS

    doc = docs.grep_doc.__doc__
    assert "\t" not in doc, "literal tab in the docstring: an escape was interpreted"
    assert "\r" not in doc, "literal CR in the docstring: an escape was interpreted"
    assert r"^url\t" in doc
    assert r"\r?$" in doc

    for schema in (TOOLS_SCHEMA, _BASE_TOOLS):
        description = next(t["function"]["description"]
                           for t in schema if t["function"]["name"] == "grep_doc")
        assert "\t" not in description
        assert "\r" not in description
        assert r"\r?$" in description, "the model must be handed the pattern verbatim"


def test_an_invalid_pattern_is_still_a_recoverable_error(tmp_path):
    cat, doc_id = _doc(tmp_path, "anything")
    res = docs.grep_doc(tmp_path, cat, doc_id, r"(unclosed")
    assert "error" in res
    assert "invalid regex" in res["error"]
