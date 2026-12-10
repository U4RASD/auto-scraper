"""Tests for grep_doc paging by `skip`.

Paging is by MATCH COUNT, not by position: the scan restarts from the top on
every call and drops the first `skip` matches. There is no resume cursor to get
wrong at a boundary — the model's rule is simply "skip the ones I have seen",
i.e. pass `skip` + `returned` back. `total_matches` is a full-scan count on every
call, so it never changes as you page and never means "at least this many".
"""
from pathlib import Path

from config import DOC_CHUNK_CHARS as W, DOC_GREP_MAX_MATCHES
from core import docs

NS = "explorer_docs"


def _persist(run_dir: Path, text: str, tool: str = "fetch_url"):
    """Persist exactly this text as a doc. Returns (category, doc_id)."""
    env = docs.handle_doc(text, {}, tool, run_dir, ns=NS, force=True)
    return env["category"], env["doc_id"]


def _hits(n: int) -> str:
    return "\n".join(f"MATCH{i}" if i % 2 == 0 else f"skip{i}" for i in range(2 * n))


def test_skip_pages_through_every_match_without_repeats(tmp_path):
    # more matches than one call can return -> several pages to walk them all
    n = DOC_GREP_MAX_MATCHES * 2 + 37
    cat, did = _persist(tmp_path, _hits(n))
    seen, skip, calls = [], 0, 0
    while True:
        r = docs.grep_doc(tmp_path, cat, did, r"MATCH\d+", skip=skip)
        calls += 1
        seen.extend(m["text"] for m in r["matches"])
        if not r["has_more"]:
            break
        skip += r["returned"]
        assert calls < 20  # guard against a paging loop that never advances
    assert seen == [f"MATCH{i}" for i in range(0, 2 * n, 2)]
    assert len(seen) == len(set(seen))  # no repeats
    assert calls == 3


def test_pages_do_not_overlap(tmp_path):
    cat, did = _persist(tmp_path, _hits(150))
    r1 = docs.grep_doc(tmp_path, cat, did, r"MATCH\d+")
    r2 = docs.grep_doc(tmp_path, cat, did, r"MATCH\d+", skip=r1["returned"])
    assert r1["returned"] == DOC_GREP_MAX_MATCHES
    assert set(m["text"] for m in r1["matches"]).isdisjoint(m["text"] for m in r2["matches"])
    assert r2["matches"][0]["text"] == f"MATCH{2 * DOC_GREP_MAX_MATCHES}"


def test_total_matches_is_stable_across_pages(tmp_path):
    cat, did = _persist(tmp_path, _hits(150))
    r1 = docs.grep_doc(tmp_path, cat, did, r"MATCH\d+")
    r2 = docs.grep_doc(tmp_path, cat, did, r"MATCH\d+", skip=r1["returned"])
    assert r1["total_matches"] == r2["total_matches"] == 150


def test_last_page_reports_no_more(tmp_path):
    cat, did = _persist(tmp_path, _hits(120))
    r = docs.grep_doc(tmp_path, cat, did, r"MATCH\d+", skip=DOC_GREP_MAX_MATCHES)
    assert r["returned"] == 20
    assert r["has_more"] is False


def test_uncapped_result_reports_no_more(tmp_path):
    cat, did = _persist(tmp_path, "a\nb\nc")
    r = docs.grep_doc(tmp_path, cat, did, r".")
    assert r["total_matches"] == 3 and r["returned"] == 3 and r["has_more"] is False


def test_skip_past_the_end_returns_nothing_and_stops(tmp_path):
    cat, did = _persist(tmp_path, _hits(10))
    r = docs.grep_doc(tmp_path, cat, did, r"MATCH\d+", skip=1_000)
    assert r["matches"] == [] and r["returned"] == 0
    assert r["total_matches"] == 10      # the count is still the truth
    assert r["has_more"] is False        # and paging stops rather than looping


def test_skip_defaults_to_zero(tmp_path):
    cat, did = _persist(tmp_path, _hits(5))
    assert docs.grep_doc(tmp_path, cat, did, r"MATCH\d+")["skip"] == 0


def test_negative_skip_is_clamped(tmp_path):
    cat, did = _persist(tmp_path, _hits(5))
    r = docs.grep_doc(tmp_path, cat, did, r"MATCH\d+", skip=-4)
    assert r["skip"] == 0 and r["matches"][0]["text"] == "MATCH0"


def test_paging_works_on_a_doc_with_no_line_structure(tmp_path):
    # the case the old line-based paging could not address at all: one line, so
    # every match sat on "line 1" and there was nowhere to resume from.
    n = DOC_GREP_MAX_MATCHES + 50
    html = "".join(f"<a href='/en/p{i}'>x</a>" for i in range(n))
    assert "\n" not in html
    cat, did = _persist(tmp_path, html)
    r1 = docs.grep_doc(tmp_path, cat, did, r"/en/p\d+")
    r2 = docs.grep_doc(tmp_path, cat, did, r"/en/p\d+", skip=r1["returned"])
    assert r1["total_matches"] == n
    assert r1["returned"] + r2["returned"] == n
    assert r2["has_more"] is False
    # and each match still points at a chunk that can be viewed
    v = docs.view_doc(tmp_path, cat, did, offset=r2["matches"][-1]["chunk"], limit=2)
    assert r2["matches"][-1]["text"] in v["text"]
