"""Subprocess-level tests for runner.py --mode dispatch."""
import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER = PROJECT_ROOT / "runner.py"


def _run_runner(args: list[str]) -> tuple[int, dict, str]:
    proc = subprocess.run(
        [sys.executable, str(RUNNER), *args],
        capture_output=True,
        text=True,
        timeout=15,
    )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    result = json.loads(lines[-1]) if lines else {}
    return proc.returncode, result, proc.stderr


def test_extract_mode_default(tmp_path):
    strat = tmp_path / "s.py"
    strat.write_text(dedent("""
        def run(url, goal, hints=None):
            return {"status": "ok", "data": {"url": url, "goal": goal}}
    """).lstrip(), encoding="utf-8")
    code, result, _ = _run_runner([str(strat), "http://x", "the goal", "null"])
    assert code == 0
    assert result["status"] == "ok"
    assert result["result"]["data"] == {"url": "http://x", "goal": "the goal"}


def test_explicit_extract_mode(tmp_path):
    strat = tmp_path / "s.py"
    strat.write_text(dedent("""
        def run(url, goal, hints=None):
            return {"status": "ok", "data": "ran"}
    """).lstrip(), encoding="utf-8")
    code, result, _ = _run_runner(["--mode", "extract", str(strat), "http://x", "g", "null"])
    assert code == 0
    assert result["status"] == "ok"


def test_discover_mode_calls_discover(tmp_path):
    strat = tmp_path / "e.py"
    strat.write_text(dedent("""
        def discover(seed_url, hints=None):
            return {"status": "ok", "urls": [seed_url + "/a", seed_url + "/b"]}
    """).lstrip(), encoding="utf-8")
    code, result, _ = _run_runner(["--mode", "discover", str(strat), "http://x", "-", "null"])
    assert code == 0
    assert result["status"] == "ok"
    assert result["result"]["urls"] == ["http://x/a", "http://x/b"]


def test_discover_mode_contract_error_if_no_discover_fn(tmp_path):
    strat = tmp_path / "e.py"
    strat.write_text(dedent("""
        def run(url, goal, hints=None):
            return {"status": "ok"}
    """).lstrip(), encoding="utf-8")
    code, result, _ = _run_runner(["--mode", "discover", str(strat), "http://x", "-", "null"])
    assert result["status"] == "contract_error"
    assert "discover" in result["message"]


def test_discover_mode_passes_hints(tmp_path):
    strat = tmp_path / "e.py"
    strat.write_text(dedent("""
        def discover(seed_url, hints=None):
            return {"status": "ok", "urls": [], "got_hint": (hints or {}).get("text")}
    """).lstrip(), encoding="utf-8")
    hints = json.dumps({"text": "find products"})
    code, result, _ = _run_runner(["--mode", "discover", str(strat), "http://x", "-", hints])
    assert result["result"]["got_hint"] == "find products"
