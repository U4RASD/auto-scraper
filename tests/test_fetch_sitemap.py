"""Tests for fetch_sitemap after the bounded-BFS redesign (review finding #5).

The tool now walks the sitemap tree breadth-first, unions every page URL, and
writes results to a doc as prefixed, tab-separated lines:
    url\t<page url>          — a harvested page URL
    sitemap\t<sitemap url>   — a sub-sitemap left uncrawled (too deep / past budget)
Descent is bounded by _SITEMAP_MAX_DEPTH and _SITEMAP_MAX_FETCHES. There is no
page-URL cap. Meta keys: source, page_count, uncrawled_sitemap_count,
sitemaps_fetched, budget_hit, depth_hit.
"""
import httpx
import pytest

import core.explorer as explorer_mod
from core.explorer import Explorer


@pytest.fixture(autouse=True)
def _block_live_robots_fetch(monkeypatch):
    """Prevent _tool_fetch_sitemap from making live HTTP calls to x.com/robots.txt."""
    def _no_network(*args, **kwargs):
        raise httpx.ConnectError("network disabled in unit test")

    monkeypatch.setattr(explorer_mod.httpx, "get", _no_network)


def _make(tmp_path):
    run_dir = tmp_path / "explorer_run"
    run_dir.mkdir(exist_ok=True)
    return Explorer(
        seed_url="https://x.com/seed",
        slug="seed_strat",
        goal="g",
        hint=None,
        extraction_strategy={"py": "", "md": ""},
        run_dir=run_dir,
    )


def _url_lines(bulk):
    return [ln.split("\t", 1)[1] for ln in bulk.splitlines() if ln.startswith("url\t")]


def _sitemap_lines(bulk):
    return [ln.split("\t", 1)[1] for ln in bulk.splitlines() if ln.startswith("sitemap\t")]


def _bulk_of(env, tmp_path):
    """Read the doc's full text whether it inlined (preview) or persisted."""
    if env.get("doc_id"):
        from core.docs import doc_path
        return doc_path((tmp_path / "explorer_run"), env["category"], env["doc_id"]).read_text(encoding="utf-8")
    return env["preview"]


def test_flat_sitemap_pages_prefixed(tmp_path, monkeypatch):
    pages = [f"https://x.com/p/{i}" for i in range(5)]
    monkeypatch.setattr(Explorer, "_fetch_one_sitemap", lambda self, sm: (pages, []))
    env = _make(tmp_path)._tool_fetch_sitemap("https://x.com/seed")
    assert env["page_count"] == 5
    assert env["uncrawled_sitemap_count"] == 0
    bulk = _bulk_of(env, tmp_path)
    assert _url_lines(bulk) == pages          # every page, url\t-prefixed
    assert _sitemap_lines(bulk) == []


def test_large_sitemap_persisted_no_cap(tmp_path, monkeypatch):
    # No page-URL cap anymore: all 3000 URLs are kept and persisted to a doc.
    pages = [f"https://x.com/p/{i}" for i in range(3000)]
    monkeypatch.setattr(Explorer, "_fetch_one_sitemap", lambda self, sm: (pages, []))
    env = _make(tmp_path)._tool_fetch_sitemap("https://x.com/seed")
    assert env["doc_id"] is not None          # large → persisted
    assert env["page_count"] == 3000          # nothing dropped
    assert "cap_hit" not in env and "truncated" not in env
    bulk = _bulk_of(env, tmp_path)
    assert len(_url_lines(bulk)) == 3000


def test_mixed_sitemap_descends_children(tmp_path, monkeypatch):
    # The old bug: a sitemap with BOTH pages and children skipped the children.
    # Now children are always descended and unioned.
    def fake(self, sm):
        if sm.endswith("/sitemap.xml"):
            return (["https://x.com/root-page"],
                    ["https://x.com/child-A.xml", "https://x.com/child-B.xml"])
        if sm.endswith("child-A.xml"):
            return (["https://x.com/a0", "https://x.com/a1"], [])
        if sm.endswith("child-B.xml"):
            return (["https://x.com/b0"], [])
        return ([], [])
    monkeypatch.setattr(Explorer, "_fetch_one_sitemap", fake)
    env = _make(tmp_path)._tool_fetch_sitemap("https://x.com/seed")
    bulk = _bulk_of(env, tmp_path)
    urls = _url_lines(bulk)
    assert "https://x.com/root-page" in urls   # direct page kept
    assert "https://x.com/a0" in urls          # child A unioned
    assert "https://x.com/a1" in urls
    assert "https://x.com/b0" in urls          # child B unioned
    assert env["page_count"] == 4
    assert env["uncrawled_sitemap_count"] == 0


def test_depth_limit_hands_back_deep_sitemaps(tmp_path, monkeypatch):
    # A child that is itself an index pointing deeper than _SITEMAP_MAX_DEPTH
    # is not fetched — it is written back as a sitemap\t pointer.
    def fake(self, sm):
        if sm.endswith("/sitemap.xml"):
            return ([], ["https://x.com/lvl1.xml"])
        if sm.endswith("lvl1.xml"):
            return (["https://x.com/p1"], ["https://x.com/lvl2.xml"])
        if sm.endswith("lvl2.xml"):
            return (["https://x.com/p2"], ["https://x.com/lvl3.xml"])
        if sm.endswith("lvl3.xml"):
            return (["https://x.com/p3-should-not-appear"], [])
        return ([], [])
    monkeypatch.setattr(Explorer, "_fetch_one_sitemap", fake)
    env = _make(tmp_path)._tool_fetch_sitemap("https://x.com/seed")
    bulk = _bulk_of(env, tmp_path)
    urls = _url_lines(bulk)
    assert "https://x.com/p1" in urls              # depth 1 fetched
    assert "https://x.com/p2" in urls              # depth 2 fetched
    assert "https://x.com/p3-should-not-appear" not in urls  # depth 3 NOT fetched
    assert "https://x.com/lvl3.xml" in _sitemap_lines(bulk)  # handed back instead
    assert env["depth_hit"] is True


def test_fetch_budget_hands_back_extra_sitemaps(tmp_path, monkeypatch):
    # More sub-sitemaps than the fetch budget: the overflow ones are handed back
    # as sitemap\t pointers, budget_hit is set.
    n = explorer_mod._SITEMAP_MAX_FETCHES + 5
    children = [f"https://x.com/sm/{i}.xml" for i in range(n)]

    def fake(self, sm):
        if sm.endswith("/sitemap.xml"):
            return ([], children)
        return ([f"https://x.com/page-from-{sm.rsplit('/', 1)[-1]}"], [])
    monkeypatch.setattr(Explorer, "_fetch_one_sitemap", fake)
    env = _make(tmp_path)._tool_fetch_sitemap("https://x.com/seed")
    assert env["budget_hit"] is True
    # fetched at most the budget (the seed fetch counts as one)
    assert env["sitemaps_fetched"] <= explorer_mod._SITEMAP_MAX_FETCHES
    assert env["uncrawled_sitemap_count"] >= 5
    bulk = _bulk_of(env, tmp_path)
    assert len(_sitemap_lines(bulk)) == env["uncrawled_sitemap_count"]


def test_no_sitemap_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(Explorer, "_fetch_one_sitemap", lambda self, sm: ([], []))
    env = _make(tmp_path)._tool_fetch_sitemap("https://x.com/seed")
    assert env == {"urls": [], "source": "none"}
