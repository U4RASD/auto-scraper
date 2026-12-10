"""Tests for core/http.py: fetch_url_summary returns the page WHOLE.

fetch_url_summary used to cap `html` at 100,000 characters. Its callers now
funnel the HTML through the doc store, which persists it verbatim and gives the
model a preview plus a doc_id — so the cap bought no context saving and only
cost fidelity.

It cost it silently, too. On a long transcript page the cut landed
above the .blog-item-content block: the stored doc ended mid-page, the agent
grepped for the container class it correctly guessed at, got nothing back
because that markup was never fetched, and spent eleven iterations on patterns
that could not match. These tests pin the page coming back whole.
"""
from types import SimpleNamespace

import pytest

from config import EXPLORER_DOCS_NS
from core import docs
from core.http import fetch_url_summary

NS = EXPLORER_DOCS_NS
OLD_CAP = 100_000  # the limit that used to be applied here


def _page(body_chars: int, marker: str = "") -> str:
    """A page whose tail sits past the old cap when body_chars is large."""
    return (
        "<html><head><title>T</title>"
        '<meta name="description" content="D">'
        "</head><body>"
        + "<p>x</p>" * body_chars
        + f'<div class="blog-item-content">{marker}</div>'
        + "</body></html>"
    )


@pytest.fixture
def fake_get(monkeypatch):
    """Swap httpx.get for a stub returning whatever HTML the test wants."""
    def install(html, status=200, content_type="text/html; charset=utf-8"):
        resp = SimpleNamespace(
            text=html,
            content=html.encode("utf-8"),
            status_code=status,
            url="https://example.com/article",
            headers={"content-type": content_type},
        )
        monkeypatch.setattr("core.http.httpx.get", lambda *a, **k: resp)
        return html
    return install


# --- the page comes back whole --------------------------------------------

def test_large_page_is_not_truncated(fake_get):
    html = fake_get(_page(30_000))
    assert len(html) > OLD_CAP                      # the fixture clears the old cap
    assert fetch_url_summary("https://example.com/article")["html"] == html


def test_content_past_the_old_cap_is_present(fake_get):
    """The large-page case: the block the agent needs sits past 100,000
    characters. Under the old cap it was simply absent from the doc."""
    fake_get(_page(30_000, marker="THE TRANSCRIPT BODY"))
    out = fetch_url_summary("https://example.com/article")
    assert out["html"].index("THE TRANSCRIPT BODY") > OLD_CAP
    assert out["html"].rstrip().endswith("</html>")  # not cut mid-document


def test_small_page_unchanged(fake_get):
    html = fake_get("<html><body><h1>Short</h1></body></html>")
    assert fetch_url_summary("https://example.com/article")["html"] == html


# --- the fields that described the cap are gone ---------------------------

def test_truncation_fields_are_removed(fake_get):
    fake_get(_page(30_000))
    out = fetch_url_summary("https://example.com/article")
    assert "html_truncated" not in out
    assert "html_full_length" not in out


def test_the_inline_metadata_still_comes_back(fake_get):
    fake_get(_page(10))
    out = fetch_url_summary("https://example.com/article")
    assert out["status_code"] == 200
    assert out["title"] == "T"
    assert out["meta_summary"]["description"] == "D"
    assert out["content_type"].startswith("text/html")
    assert out["final_url"] == "https://example.com/article"


def test_fetch_error_still_returns_an_error_dict(monkeypatch):
    import httpx

    def boom(*a, **k):
        raise httpx.ConnectError("no route to host")

    monkeypatch.setattr("core.http.httpx.get", boom)
    out = fetch_url_summary("https://example.com/article")
    assert out == {"error": "ConnectError: no route to host"}


# --- end to end: whole page reaches the doc store -------------------------

def test_the_whole_page_reaches_the_doc_store(fake_get, tmp_path):
    """What the cap actually cost: the doc is the page, so a pattern the model
    writes against markup near the end still matches."""
    html = fake_get(_page(30_000, marker="THE TRANSCRIPT BODY"))
    summary = fetch_url_summary("https://example.com/article")
    env = docs.handle_doc(summary.pop("html"), summary, "fetch_url", tmp_path, ns=NS)

    stored = docs.resolve_doc(tmp_path, env["category"], env["doc_id"])
    assert stored.read_text(encoding="utf-8") == html

    hit = docs.grep_doc(tmp_path, env["category"], env["doc_id"],
                        r'class="blog-item-content">[^<]*')
    assert hit["total_matches"] == 1
    window = docs.view_doc(tmp_path, env["category"], env["doc_id"],
                           offset=hit["matches"][0]["chunk"], limit=2)
    assert "THE TRANSCRIPT BODY" in window["text"]



# --- an absurd body is refused, never trimmed ------------------------------

def test_a_body_over_the_ceiling_is_refused_not_truncated(monkeypatch):
    """The one thing the removed cap did buy: a response that is not a page
    cannot be decoded into one. Refused whole — a trimmed body would put the
    old silent-cut bug back, one order of magnitude further out."""
    from core import http as http_mod

    class _Resp:
        status_code = 200
        url = "https://example.com/dump"
        headers = {"content-type": "text/html", "content-length": "999999999"}
        content = b"x" * (http_mod._MAX_DECODE_BYTES + 1)

        @property
        def text(self):
            raise AssertionError("body decoded despite being over the ceiling")

    monkeypatch.setattr("core.http.httpx.get", lambda *a, **k: _Resp())
    out = fetch_url_summary("https://example.com/dump")

    assert "html" not in out                      # nothing partial handed back
    assert "nothing was truncated" in out["error"]
    assert str(http_mod._MAX_DECODE_BYTES) in out["error"]
    assert out["status_code"] == 200               # metadata still rides along
    assert out["final_url"] == "https://example.com/dump"


def test_a_real_page_is_nowhere_near_the_ceiling(fake_get):
    """The ceiling must not touch anything the old 100KB cap was cutting: those
    pages are the reason the cap went, and they still come back whole."""
    from core import http as http_mod

    html = fake_get(_page(30_000))
    assert OLD_CAP < len(html) < http_mod._MAX_DECODE_BYTES // 100
    assert fetch_url_summary("https://example.com/article")["html"] == html


# --- binary responses are not decoded --------------------------------------

@pytest.fixture
def fake_get_binary(monkeypatch):
    """A response whose body must never be touched: reading .text fails the test.

    This is what pins the check as running BEFORE the decode. A check that runs
    on resp.text has already produced the noise it exists to prevent.
    """
    def install(content_type, status=200, content_length=None):
        class _Resp:
            status_code = status
            url = "https://arxiv.org/pdf/1706.03762"
            headers = {"content-type": content_type,
                       **({"content-length": content_length} if content_length else {})}

            @property
            def text(self):
                raise AssertionError("resp.text was decoded on a binary response")

        monkeypatch.setattr("core.http.httpx.get", lambda *a, **k: _Resp())
    return install


def test_pdf_is_declined_not_decoded(fake_get_binary):
    fake_get_binary("application/pdf", content_length="2101234")
    out = fetch_url_summary("https://arxiv.org/pdf/1706.03762")
    assert "html" not in out
    assert "application/pdf" in out["error"]


def test_declined_response_still_carries_its_metadata(fake_get_binary):
    """The agent has to be able to pick another route without re-fetching."""
    fake_get_binary("application/pdf", content_length="2101234")
    out = fetch_url_summary("https://arxiv.org/pdf/1706.03762")
    assert out["status_code"] == 200
    assert out["final_url"] == "https://arxiv.org/pdf/1706.03762"
    assert out["content_type"] == "application/pdf"
    assert out["content_length"] == "2101234"


@pytest.mark.parametrize("content_type", [
    "application/pdf; charset=binary",
    "APPLICATION/PDF",
    "image/png",
    "video/mp4",
    "application/zip",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
])
def test_known_binary_types_are_declined(fake_get_binary, content_type):
    fake_get_binary(content_type)
    assert "html" not in fetch_url_summary("https://example.com/file")


# --- everything else still decodes -----------------------------------------

@pytest.mark.parametrize("content_type", [
    "text/html; charset=utf-8",
    "text/plain",                  # robots.txt
    "application/xml",             # sitemap.xml
    "application/rss+xml",
    "application/json",
    "application/octet-stream",    # ambiguous: decode, don't guess
])
def test_non_binary_types_still_return_the_page(fake_get, content_type):
    html = fake_get(_page(10), content_type=content_type)
    assert fetch_url_summary("https://example.com/article")["html"] == html


def test_a_missing_content_type_header_still_decodes(monkeypatch):
    """A server that sends no Content-Type worked before this check and has to
    keep working: the denylist declines only what it positively recognises."""
    html = _page(10)
    resp = SimpleNamespace(text=html, content=html.encode("utf-8"), status_code=200,
                           url="https://example.com/article", headers={})
    monkeypatch.setattr("core.http.httpx.get", lambda *a, **k: resp)
    out = fetch_url_summary("https://example.com/article")
    assert out["html"] == html
    assert out["content_type"] is None
