"""CLI-surface tests for main.py that don't require Docker/OpenRouter."""
import subprocess
import sys
from pathlib import Path

import main

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_run_one_cached_rejects_structurally_empty_data(monkeypatch):
    """Regression: a status=ok return whose data is keyed-but-blank must be
    reported as failed (reason=empty_data), not passed. bool(data) used to be
    True for {"title": "", "levels": {}}."""
    monkeypatch.setattr(
        main,
        "run_strategy",
        lambda slug, url, goal, hints: {
            "status": "ok",
            "result": {"status": "ok", "data": {"title": "", "levels": {}}},
        },
    )
    r = main._run_one_cached("s1", "http://x", "g", None)
    assert r["passed"] is False
    assert r["reason"] == "empty_data"
    assert r["data"] is None


def test_run_one_cached_accepts_meaningful_data(monkeypatch):
    monkeypatch.setattr(
        main,
        "run_strategy",
        lambda slug, url, goal, hints: {
            "status": "ok",
            "result": {"status": "ok", "data": {"title": "Real", "levels": {}}},
        },
    )
    r = main._run_one_cached("s1", "http://x", "g", None)
    assert r["passed"] is True
    assert r["data"] == {"title": "Real", "levels": {}}


def test_explore_and_urls_file_are_mutually_exclusive(tmp_path):
    urls = tmp_path / "u.txt"
    urls.write_text("http://x\n", encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable, "main.py",
            "http://x", "--goal", "g",
            "--explore", "--urls-file", str(urls),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 2
    assert "mutually exclusive" in proc.stderr


def test_help_lists_explore_flags():
    proc = subprocess.run(
        [sys.executable, "main.py", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0
    assert "--explore" in proc.stdout
    assert "--explore-max" in proc.stdout
    assert "--no-explore-router" in proc.stdout
