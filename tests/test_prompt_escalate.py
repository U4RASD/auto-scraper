"""Tests for _prompt_escalate in main.py — focused on the bug where the
seed URL's --truth was being passed to a different escalated URL.
"""
from pathlib import Path

import main


def _make_fake_agent(captured: dict):
    """Factory: returns a fresh fake StrongAgent class that records init kwargs
    into the supplied dict. Each test gets its own captured dict, so there's no
    shared mutable class state to remember to reset.
    """

    class FakeAgent:
        run_dir = Path("/tmp/_fake_run_dir")

        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def run(self):
            return {"success": False, "strategy": None}

    return FakeAgent


def test_prompt_escalate_does_not_pass_truth(monkeypatch, tmp_path):
    """Verifies `_prompt_escalate` constructs the escalated `StrongAgent`
    without a `truth` kwarg — the seed URL's truth must not leak through to
    the (different) escalated URL.
    """
    urls_file = tmp_path / "u.txt"
    urls_file.write_text("http://seed\nhttp://other\n", encoding="utf-8")

    captured: dict = {}
    monkeypatch.setattr(main, "StrongAgent", _make_fake_agent(captured))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("click.prompt", lambda *a, **kw: "1")

    failures = [{"url": "http://other", "reason": "boom"}]
    main._prompt_escalate(failures, str(urls_file), goal="g", hints=None)

    assert "kwargs" in captured, "StrongAgent was not constructed"
    kwargs = captured["kwargs"]
    # The fix: truth must not be forwarded at all — not even as an explicit
    # `truth=None`, which would still represent a regression of the original bug.
    assert "truth" not in kwargs, (
        f"truth should not be passed at all, got: {kwargs.get('truth')!r}"
    )
    # Sanity: the escalated URL is the chosen failure, not the seed.
    assert kwargs.get("url") == "http://other"


def test_prompt_escalate_skip_writes_remaining_file(monkeypatch, tmp_path):
    """Pressing enter at the prompt should write all failing URLs to the
    .remaining file and return without invoking the strong agent.
    """
    urls_file = tmp_path / "u.txt"
    urls_file.write_text("http://seed\nhttp://a\nhttp://b\n", encoding="utf-8")

    captured: dict = {}
    monkeypatch.setattr(main, "StrongAgent", _make_fake_agent(captured))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("click.prompt", lambda *a, **kw: "")

    failures = [
        {"url": "http://a", "reason": "x"},
        {"url": "http://b", "reason": "y"},
    ]
    main._prompt_escalate(failures, str(urls_file), goal="g", hints=None)

    remaining = urls_file.with_suffix(urls_file.suffix + ".remaining")
    assert remaining.exists()
    lines = [l for l in remaining.read_text(encoding="utf-8").splitlines() if l]
    assert lines == ["http://a", "http://b"]
    # Strong agent should not have been invoked when the user skipped.
    assert "kwargs" not in captured
