"""Unit tests for ExploreRouter with monkeypatched sandbox.

v2 note: on failure the router no longer returns per-run diagnostics at the
top level. The failure payload is {success, via, reason, slug, attempts,
selector_reason, cost}; sample_results / filter_stats / urls now live inside
each attempt record in `attempts`. Failure reasons are "no_candidates"
(nothing was ever run) or "all_attempts_failed" (>=1 attempt ran and failed).
The success payload keeps the v1 top-level fields and adds explore_slug /
attempts / selector_reason.
"""
from core import explore_router as er
from core import memory_manager
from core.url_utils import filter_explore_urls


def _install_explore_strategy(tmp_strategies_dir, slug="s1"):
    md = (
        "---\n"
        f"name: {slug}.explore\n"
        "description: x\n"
        "site_type: t\n"
        "target_page_type: p\n"
        "method: sitemap_xml\n"
        "validated_on: [example.com]\n"
        "confidence: 0.8\n"
        "version: '1.0'\n"
        "---\n"
    )
    memory_manager.save_explore_strategy(slug, "def discover(s,h=None):pass", md)
    # also need an extraction strategy file with the same slug for sample_extract
    (tmp_strategies_dir / f"{slug}.py").write_text("def run(u,g,hints=None): pass\n", encoding="utf-8")
    (tmp_strategies_dir / f"{slug}.md").write_text(
        "---\n"
        f"name: {slug}\n"
        "description: x\n"
        "site_type: t\n"
        "goal: g\n"
        "validated_on: [example.com]\n"
        "confidence: 0.9\n"
        "version: '1.0'\n"
        "---\n",
        encoding="utf-8",
    )


def _no_selector(monkeypatch):
    """Guard: these tests exhaust the catalog (the only strategy is the one
    already tried) or start with an empty catalog, so the Tier-1 selector must
    return without making an LLM call. Fail loudly if it tries."""
    monkeypatch.setattr(
        "core.explore_router.chat",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("selector LLM must not be called")),
    )


def test_no_cached_explore_strategy_returns_miss(tmp_strategies_dir, monkeypatch):
    _no_selector(monkeypatch)
    router = er.ExploreRouter(slug="unknown", seed_url="http://x", goal="g", hints=None)
    out = router.run()
    assert out["success"] is False
    # v2: no exact slug + empty catalog -> nothing was ever run.
    assert out["reason"] == "no_candidates"
    assert out["attempts"] == []


def _accept_judge(monkeypatch, reason="looks good"):
    """Stub the semantic judge to accept, so sample validation depends only on
    the structural gate. Patches the canonical module so both Router and
    ExploreRouter see it."""
    monkeypatch.setattr(
        "core.semantic_judge.judge",
        lambda client, tracker, **kw: (True, reason),
    )


def _reject_judge(monkeypatch, reason="core content empty"):
    monkeypatch.setattr(
        "core.semantic_judge.judge",
        lambda client, tracker, **kw: (False, reason),
    )


def test_cache_hit_and_all_samples_pass(tmp_strategies_dir, monkeypatch):
    slug = "s1"
    _install_explore_strategy(tmp_strategies_dir, slug)
    urls = [f"http://example.com/p/{i}" for i in range(5)]

    def fake_explore(slug_, seed_url, hints):
        return {"status": "ok", "result": {"status": "ok", "urls": urls}}

    def fake_extract(slug_, url, goal, hints):
        return {"status": "ok", "result": {"status": "ok", "data": {"title": f"T-{url}"}}}

    monkeypatch.setattr("core.explore_router.run_explore_strategy", fake_explore)
    monkeypatch.setattr("core.explore_router.run_strategy", fake_extract)
    _accept_judge(monkeypatch)

    router = er.ExploreRouter(slug=slug, seed_url="http://example.com", goal="g", hints=None)
    out = router.run()
    assert out["success"] is True
    assert out["urls"] == urls
    assert len(out["sample_validated"]) == 2  # EXPLORE_SAMPLE_SIZE default
    # v2: the exploring slug is reported and equals the extraction slug here.
    assert out["explore_slug"] == slug


def test_sample_with_meaningful_data_but_judge_rejects_fails(tmp_strategies_dir, monkeypatch):
    """The semantic judge gate: data passes the cheap structural check (a title
    is present) but the judge rejects it because the goal's core content is
    missing. This is the partial-extraction case bool(data) and
    has_meaningful_data both miss."""
    slug = "s1"
    _install_explore_strategy(tmp_strategies_dir, slug)
    urls = [f"http://example.com/p/{i}" for i in range(5)]

    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda s, u, h: {"status": "ok", "result": {"status": "ok", "urls": urls}},
    )
    monkeypatch.setattr(
        "core.explore_router.run_strategy",
        lambda s, u, g, h: {"status": "ok", "result": {"status": "ok", "data": {"title": "X", "levels": {}}}},
    )
    _reject_judge(monkeypatch, reason="per-level body empty")
    _no_selector(monkeypatch)

    router = er.ExploreRouter(slug=slug, seed_url="http://example.com", goal="g", hints=None)
    out = router.run()
    assert out["success"] is False
    assert out["reason"] == "all_attempts_failed"
    att = out["attempts"][0]
    assert att["outcome"] == "adaptable"  # URLs found, samples failed
    assert att["reason"] == "sample_validation_failed"
    assert "semantic_reject" in att["sample_results"][0]["reason"]


def test_blank_data_skips_judge(tmp_strategies_dir, monkeypatch):
    """Blank data must fail on the cheap gate without ever invoking the (paid)
    judge — judge calls cost money, so don't spend them on obvious junk."""
    slug = "s1"
    _install_explore_strategy(tmp_strategies_dir, slug)
    urls = [f"http://example.com/p/{i}" for i in range(5)]

    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda s, u, h: {"status": "ok", "result": {"status": "ok", "urls": urls}},
    )
    monkeypatch.setattr(
        "core.explore_router.run_strategy",
        lambda s, u, g, h: {"status": "ok", "result": {"status": "ok", "data": {"title": "", "levels": {}}}},
    )

    def boom(*a, **k):
        raise AssertionError("judge must not be called for blank data")

    monkeypatch.setattr("core.semantic_judge.judge", boom)
    _no_selector(monkeypatch)

    router = er.ExploreRouter(slug=slug, seed_url="http://example.com", goal="g", hints=None)
    out = router.run()
    assert out["success"] is False
    assert out["reason"] == "all_attempts_failed"
    att = out["attempts"][0]
    assert att["sample_results"][0]["reason"] == "empty_data"


def test_cache_hit_but_sample_fails_returns_failure(tmp_strategies_dir, monkeypatch):
    slug = "s1"
    _install_explore_strategy(tmp_strategies_dir, slug)
    urls = [f"http://example.com/p/{i}" for i in range(5)]

    def fake_explore(slug_, seed_url, hints):
        return {"status": "ok", "result": {"status": "ok", "urls": urls}}

    def fake_extract(slug_, url, goal, hints):
        return {"status": "ok", "result": {"status": "error", "reason": "no data"}}

    monkeypatch.setattr("core.explore_router.run_explore_strategy", fake_explore)
    monkeypatch.setattr("core.explore_router.run_strategy", fake_extract)
    _no_selector(monkeypatch)

    router = er.ExploreRouter(slug=slug, seed_url="http://example.com", goal="g", hints=None)
    out = router.run()
    assert out["success"] is False
    assert out["reason"] == "all_attempts_failed"
    att = out["attempts"][0]
    assert att["outcome"] == "adaptable"
    assert "strategy_error" in att["sample_results"][0]["reason"]


def test_structurally_present_but_empty_data_fails_sample(tmp_strategies_dir, monkeypatch):
    """Regression: a strategy that returns status=ok with a keyed-but-blank
    data dict ({"title": "", "levels": {}}) must NOT count as a passing sample.
    Previously bool(data) was True for any non-empty dict, so blank extractions
    were silently accepted and a weak strategy got its confidence bumped."""
    slug = "s1"
    _install_explore_strategy(tmp_strategies_dir, slug)
    urls = [f"http://example.com/p/{i}" for i in range(5)]

    def fake_explore(slug_, seed_url, hints):
        return {"status": "ok", "result": {"status": "ok", "urls": urls}}

    def fake_extract(slug_, url, goal, hints):
        return {"status": "ok", "result": {"status": "ok", "data": {"title": "", "levels": {}}}}

    monkeypatch.setattr("core.explore_router.run_explore_strategy", fake_explore)
    monkeypatch.setattr("core.explore_router.run_strategy", fake_extract)
    _no_selector(monkeypatch)

    router = er.ExploreRouter(slug=slug, seed_url="http://example.com", goal="g", hints=None)
    out = router.run()
    assert out["success"] is False
    assert out["reason"] == "all_attempts_failed"
    assert out["attempts"][0]["reason"] == "sample_validation_failed"


def test_empty_url_list_returns_failure(tmp_strategies_dir, monkeypatch):
    slug = "s1"
    _install_explore_strategy(tmp_strategies_dir, slug)

    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda s, u, h: {"status": "ok", "result": {"status": "ok", "urls": []}},
    )
    _no_selector(monkeypatch)

    router = er.ExploreRouter(slug=slug, seed_url="http://x", goal="g", hints=None)
    out = router.run()
    assert out["success"] is False
    assert out["reason"] == "all_attempts_failed"
    att = out["attempts"][0]
    assert att["outcome"] == "broken"
    assert att["reason"] == "empty_url_list"


def test_successful_run_bumps_confidence(tmp_strategies_dir, monkeypatch):
    slug = "s1"
    _install_explore_strategy(tmp_strategies_dir, slug)
    urls = [f"http://example.com/p/{i}" for i in range(3)]
    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda s, u, h: {"status": "ok", "result": {"status": "ok", "urls": urls}},
    )
    monkeypatch.setattr(
        "core.explore_router.run_strategy",
        lambda s, u, g, h: {"status": "ok", "result": {"status": "ok", "data": {"x": 1}}},
    )
    _accept_judge(monkeypatch)

    before = memory_manager.list_explore_strategies()[0]["confidence"]
    er.ExploreRouter(slug=slug, seed_url="http://example.com", goal="g", hints=None).run()
    after = memory_manager.list_explore_strategies()[0]["confidence"]
    assert after > before


# ---------------------------------------------------------------------------
# filter_explore_urls helper tests


_STATS_KEYS = {"input", "output", "dropped_dup", "dropped_seed", "dropped_off_domain", "dropped_invalid"}


def test_filter_dedup_preserves_order():
    urls = ["https://x.com/a", "https://x.com/a", "https://x.com/b"]
    out, stats = filter_explore_urls(urls, seed_url="https://x.com/")
    assert out == ["https://x.com/a", "https://x.com/b"]
    assert stats["dropped_dup"] == 1
    assert stats["input"] == 3
    assert stats["output"] == 2


def test_filter_drops_exact_seed():
    seed = "https://x.com/seed"
    urls = ["https://x.com/a", seed, "https://x.com/b"]
    out, stats = filter_explore_urls(urls, seed_url=seed)
    assert seed not in out
    assert out == ["https://x.com/a", "https://x.com/b"]
    assert stats["dropped_seed"] == 1


def test_filter_drops_seed_with_fragment_difference():
    seed = "https://x.com/seed"
    urls = ["https://x.com/seed#section", "https://x.com/a"]
    out, stats = filter_explore_urls(urls, seed_url=seed)
    assert out == ["https://x.com/a"]
    assert stats["dropped_seed"] == 1


def test_filter_drops_off_domain():
    urls = ["https://x.com/a", "https://y.com/a", "https://x.com/b"]
    out, stats = filter_explore_urls(urls, seed_url="https://x.com/")
    assert out == ["https://x.com/a", "https://x.com/b"]
    assert stats["dropped_off_domain"] == 1


def test_filter_subdomain_treated_as_off_domain():
    # seed is www.x.com; bare x.com is a different host and is dropped.
    urls = ["https://x.com/a", "https://www.x.com/b"]
    out, stats = filter_explore_urls(urls, seed_url="https://www.x.com/")
    assert out == ["https://www.x.com/b"]
    assert stats["dropped_off_domain"] == 1


def test_filter_drops_invalid_no_hostname():
    urls = ["not-a-url", "https://x.com/a", "/relative/path", ""]
    out, stats = filter_explore_urls(urls, seed_url="https://x.com/")
    assert out == ["https://x.com/a"]
    # "not-a-url", "/relative/path", and "" all lack a hostname.
    assert stats["dropped_invalid"] == 3


def test_filter_stats_keys_present_and_counted():
    seed = "https://x.com/seed"
    urls = [
        "https://x.com/a",        # keep
        "https://x.com/a",        # dup
        "https://y.com/b",        # off-domain
        seed,                     # seed
        "no-host",                # invalid
        "https://x.com/c",        # keep
    ]
    out, stats = filter_explore_urls(urls, seed_url=seed)
    assert set(stats.keys()) == _STATS_KEYS
    assert stats["input"] == 6
    assert stats["output"] == 2
    assert stats["dropped_dup"] == 1
    assert stats["dropped_seed"] == 1
    assert stats["dropped_off_domain"] == 1
    assert stats["dropped_invalid"] == 1
    assert out == ["https://x.com/a", "https://x.com/c"]


def test_filter_order_preservation_modulo_drops():
    seed = "https://x.com/seed"
    urls = [
        "https://x.com/c",
        "https://y.com/skip",
        "https://x.com/a",
        seed,
        "https://x.com/b",
        "https://x.com/c",  # dup of first
    ]
    out, _ = filter_explore_urls(urls, seed_url=seed)
    assert out == ["https://x.com/c", "https://x.com/a", "https://x.com/b"]


def test_filter_hostname_case_insensitive():
    urls = ["https://X.COM/a", "https://x.com/b"]
    out, stats = filter_explore_urls(urls, seed_url="https://x.com/")
    assert out == ["https://X.COM/a", "https://x.com/b"]
    assert stats["dropped_off_domain"] == 0


def test_filter_query_string_distinct_from_seed():
    # Different ?id= values are distinct articles; only exact seed is dropped.
    seed = "https://x.com/p"
    urls = ["https://x.com/p?id=1", "https://x.com/p?id=2", seed]
    out, stats = filter_explore_urls(urls, seed_url=seed)
    assert out == ["https://x.com/p?id=1", "https://x.com/p?id=2"]
    assert stats["dropped_seed"] == 1


def test_filter_keeps_trailing_slash_distinct_from_seed():
    seed = "https://x.com/foo"
    out, stats = filter_explore_urls(["https://x.com/foo/"], seed_url=seed)
    assert out == ["https://x.com/foo/"]
    assert stats["dropped_seed"] == 0


# ---------------------------------------------------------------------------
# End-to-end: ExploreRouter wires the filter through.


def test_router_filters_urls_end_to_end(tmp_strategies_dir, monkeypatch):
    slug = "s1"
    _install_explore_strategy(tmp_strategies_dir, slug)
    seed = "http://example.com/seed"
    contaminated = [
        "http://example.com/a",
        "http://example.com/a",          # dup
        "http://other.com/b",            # off-domain
        seed,                            # seed
        "http://example.com/c",
    ]

    def fake_explore(slug_, seed_url, hints):
        return {"status": "ok", "result": {"status": "ok", "urls": contaminated}}

    def fake_extract(slug_, url, goal, hints):
        return {"status": "ok", "result": {"status": "ok", "data": {"x": 1}}}

    monkeypatch.setattr("core.explore_router.run_explore_strategy", fake_explore)
    monkeypatch.setattr("core.explore_router.run_strategy", fake_extract)
    _accept_judge(monkeypatch)

    router = er.ExploreRouter(slug=slug, seed_url=seed, goal="g", hints=None)
    out = router.run()
    assert out["success"] is True
    assert out["urls"] == ["http://example.com/a", "http://example.com/c"]
    assert "filter_stats" in out
    fs = out["filter_stats"]
    assert fs["input"] == 5
    assert fs["output"] == 2
    assert fs["dropped_dup"] == 1
    assert fs["dropped_seed"] == 1
    assert fs["dropped_off_domain"] == 1
    assert fs["dropped_invalid"] == 0


def test_router_empty_after_filter_returns_failure(tmp_strategies_dir, monkeypatch):
    slug = "s1"
    _install_explore_strategy(tmp_strategies_dir, slug)
    seed = "http://example.com/seed"
    # All entries get filtered out — only seed and off-domain.
    contaminated = [seed, "http://other.com/x"]

    monkeypatch.setattr(
        "core.explore_router.run_explore_strategy",
        lambda s, u, h: {"status": "ok", "result": {"status": "ok", "urls": contaminated}},
    )
    _no_selector(monkeypatch)

    router = er.ExploreRouter(slug=slug, seed_url=seed, goal="g", hints=None)
    out = router.run()
    assert out["success"] is False
    assert out["reason"] == "all_attempts_failed"
    att = out["attempts"][0]
    assert att["outcome"] == "broken"
    assert att["reason"] == "empty_url_list"
    assert att["filter_stats"]["output"] == 0
    assert att["filter_stats"]["dropped_seed"] == 1
    assert att["filter_stats"]["dropped_off_domain"] == 1
