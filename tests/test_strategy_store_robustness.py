"""Strategy-store robustness in memory_manager.

Both bugs here are the same class the memory side already fixed: one
unparseable file taking a whole index down, and a model-supplied name
reaching a host path unchecked. list_memories and read_memory were guarded
when memory notes were added; list_strategies and read_strategy were not.
"""
import pytest

from core import memory_manager as mm


@pytest.fixture
def strategies(tmp_path, monkeypatch):
    d = tmp_path / "strategies"
    d.mkdir()
    monkeypatch.setattr(mm, "STRATEGIES_DIR", d)
    return d


def _strategy(d, slug, card="---\nsite_type: news\n---\n"):
    (d / f"{slug}.py").write_text("CODE", encoding="utf-8")
    (d / f"{slug}.md").write_text(card, encoding="utf-8")


def _explore(d, slug, card="---\nmethod: sitemap\n---\n"):
    (d / f"{slug}.explore.py").write_text("ECODE", encoding="utf-8")
    (d / f"{slug}.explore.md").write_text(card, encoding="utf-8")


# --------------------------------------------------------------------------
# One bad card must not take the index down
# --------------------------------------------------------------------------

def test_list_strategies_skips_an_unparseable_card(strategies):
    """The router builds this index on every run, so a raise here stops it
    before it can pick anything. Losing one strategy beats losing all of them."""
    _strategy(strategies, "good")
    _strategy(strategies, "bad", "---\nsite_type: [unclosed\n---\n")
    assert [s["slug"] for s in mm.list_strategies()] == ["good"]


def test_list_explore_strategies_skips_an_unparseable_card(strategies):
    _explore(strategies, "good")
    _explore(strategies, "bad", "---\nmethod: [unclosed\n---\n")
    assert [s["slug"] for s in mm.list_explore_strategies()] == ["good"]


def test_a_card_without_its_py_file_is_still_skipped(strategies):
    """Pre-existing behaviour, pinned so the try/except above doesn't mask it."""
    (strategies / "orphan.md").write_text("---\nsite_type: news\n---\n", encoding="utf-8")
    assert mm.list_strategies() == []


# --------------------------------------------------------------------------
# Slugs reaching the filesystem
# --------------------------------------------------------------------------

@pytest.fixture
def bait(strategies, tmp_path):
    """Plant readable files exactly where a traversal slug would land, so the
    slug check is the only thing that can stop it. Without this the tests pass
    for the wrong reason: '../outside' names a file that doesn't exist anyway."""
    (tmp_path / "outside.py").write_text("SECRET", encoding="utf-8")
    (tmp_path / "outside.md").write_text("---\nsite_type: leaked\n---\n", encoding="utf-8")
    (tmp_path / "outside.explore.py").write_text("SECRET", encoding="utf-8")
    (tmp_path / "outside.explore.md").write_text("---\nmethod: leaked\n---\n", encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("bad", ["../outside", "a/b", "..", "Upper", "", None, 7])
def test_read_strategy_refuses_a_bad_slug(bait, bad):
    """save_strategy has always validated the slug; the read side did not, so a
    model-supplied '../x' read a file outside STRATEGIES_DIR."""
    assert mm.read_strategy(bad) == {"py": None, "md": None}


@pytest.mark.parametrize("bad", ["../outside", "a/b", "..", "Upper", "", None, 7])
def test_read_explore_strategy_refuses_a_bad_slug(bait, bad):
    assert mm.read_explore_strategy(bad) == {"py": None, "md": None}


@pytest.mark.parametrize("bad", ["../outside", "a/b", "..", None, 7])
def test_has_explore_strategy_refuses_a_bad_slug(bait, bad):
    assert mm.has_explore_strategy(bad) is False


def test_update_cards_no_op_on_a_bad_slug(bait):
    """Writes, so the traversal risk is worse than on a read. The bait cards
    outside STRATEGIES_DIR must come back byte-identical."""
    before = (bait / "outside.md").read_text(encoding="utf-8")
    before_e = (bait / "outside.explore.md").read_text(encoding="utf-8")
    mm.update_strategy_card("../outside", confidence_delta=0.5, add_validated_domain="x.com")
    mm.update_explore_card("../outside", confidence_delta=0.5, add_validated_domain="x.com")
    assert (bait / "outside.md").read_text(encoding="utf-8") == before
    assert (bait / "outside.explore.md").read_text(encoding="utf-8") == before_e


def test_nothing_outside_the_strategies_dir_is_reachable(bait):
    for r in (mm.read_strategy("../outside"), mm.read_explore_strategy("../outside")):
        assert r["py"] is None and r["md"] is None
    assert (bait / "outside.py").read_text(encoding="utf-8") == "SECRET"


# --------------------------------------------------------------------------
# The normal paths still work
# --------------------------------------------------------------------------

def test_save_read_and_update_round_trip(strategies):
    mm.save_strategy("news_site", "CODE", "---\nsite_type: news\n---\n")
    assert mm.read_strategy("news_site")["py"] == "CODE"
    mm.update_strategy_card("news_site", confidence_delta=0.2, add_validated_domain="x.com")
    card = (strategies / "news_site.md").read_text(encoding="utf-8")
    assert "confidence: 0.7" in card and "x.com" in card


def test_explore_save_read_and_update_round_trip(strategies):
    mm.save_explore_strategy("news_site", "ECODE", "---\nmethod: sitemap\n---\n")
    assert mm.has_explore_strategy("news_site") is True
    assert mm.read_explore_strategy("news_site")["py"] == "ECODE"
    mm.update_explore_card("news_site", confidence_delta=0.1)
    assert "confidence" in (strategies / "news_site.explore.md").read_text(encoding="utf-8")


def test_a_valid_but_absent_slug_still_reads_as_a_miss(strategies):
    """An invalid slug and a missing one return the same shape, so callers
    need no new branch."""
    assert mm.read_strategy("not_saved_yet") == {"py": None, "md": None}


@pytest.mark.parametrize("slug", ["news_site", "a-b-c", "x1", "a"])
def test_ordinary_slugs_are_accepted(strategies, slug):
    _strategy(strategies, slug)
    assert mm.read_strategy(slug)["py"] == "CODE"
