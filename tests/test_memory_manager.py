"""Unit tests for memory_manager explore helpers."""
from core import memory_manager


def test_has_explore_strategy_false_when_missing(tmp_strategies_dir):
    assert memory_manager.has_explore_strategy("nope") is False


def test_save_and_read_explore_strategy_roundtrip(tmp_strategies_dir):
    slug = "books_toscrape_product"
    code = "def discover(seed_url, hints=None):\n    return {'status': 'ok', 'urls': []}\n"
    md = (
        "---\n"
        f"name: {slug}.explore\n"
        "description: Test explore strategy\n"
        "site_type: static_html\n"
        "target_page_type: product\n"
        "method: sitemap_xml\n"
        "validated_on: [books.toscrape.com]\n"
        "confidence: 0.9\n"
        "version: '1.0'\n"
        "---\n\n# explore\n"
    )
    memory_manager.save_explore_strategy(slug, code, md)

    assert memory_manager.has_explore_strategy(slug) is True
    loaded = memory_manager.read_explore_strategy(slug)
    assert loaded["py"] == code
    assert loaded["md"] == md


def test_save_explore_strategy_rejects_bad_yaml(tmp_strategies_dir):
    import pytest

    bad = "---\nname: test: bad\n---\n"
    with pytest.raises(ValueError):
        memory_manager.save_explore_strategy("x", "def discover(s,h=None):pass", bad)


def test_list_explore_strategies_returns_frontmatter(tmp_strategies_dir):
    slug = "books_toscrape_product"
    md = (
        "---\n"
        f"name: {slug}.explore\n"
        "description: Find similar products\n"
        "site_type: static_html\n"
        "target_page_type: product\n"
        "method: sitemap_xml\n"
        "validated_on:\n"
        "  - books.toscrape.com\n"
        "confidence: 0.9\n"
        "version: '1.0'\n"
        "---\n"
    )
    memory_manager.save_explore_strategy(slug, "def discover(s,h=None):pass", md)

    items = memory_manager.list_explore_strategies()
    assert len(items) == 1
    item = items[0]
    assert item["slug"] == slug
    assert item["site_type"] == "static_html"
    assert item["target_page_type"] == "product"
    assert item["method"] == "sitemap_xml"
    assert item["confidence"] == 0.9
    assert item["validated_on"] == ["books.toscrape.com"]


def test_update_explore_card_bumps_confidence_and_domain(tmp_strategies_dir):
    slug = "s1"
    md = (
        "---\n"
        f"name: {slug}.explore\n"
        "description: x\n"
        "site_type: t\n"
        "target_page_type: p\n"
        "method: sitemap_xml\n"
        "validated_on: [a.com]\n"
        "confidence: 0.5\n"
        "version: '1.0'\n"
        "---\n"
    )
    memory_manager.save_explore_strategy(slug, "def discover(s,h=None):pass", md)

    memory_manager.update_explore_card(slug, confidence_delta=0.2, add_validated_domain="b.com")

    reloaded = memory_manager.list_explore_strategies()[0]
    assert reloaded["confidence"] == 0.7
    assert "b.com" in reloaded["validated_on"]
    assert "a.com" in reloaded["validated_on"]


def test_update_explore_card_clamps_confidence(tmp_strategies_dir):
    slug = "s2"
    md = (
        "---\n"
        f"name: {slug}.explore\n"
        "description: x\n"
        "site_type: t\n"
        "target_page_type: p\n"
        "method: sitemap_xml\n"
        "validated_on: []\n"
        "confidence: 0.95\n"
        "version: '1.0'\n"
        "---\n"
    )
    memory_manager.save_explore_strategy(slug, "def discover(s,h=None):pass", md)

    memory_manager.update_explore_card(slug, confidence_delta=0.5)
    assert memory_manager.list_explore_strategies()[0]["confidence"] == 1.0

    memory_manager.update_explore_card(slug, confidence_delta=-2.0)
    assert memory_manager.list_explore_strategies()[0]["confidence"] == 0.0
